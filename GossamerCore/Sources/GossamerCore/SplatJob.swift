import Foundation
import Metal
import simd

/// Photos in, splat out. Runs on the caller's thread; `report` may throw to stop.
public final class SplatJob
{
    public let photos: PhotoSet
    public let settings: SplatSettings
    private let gpu: GPU
    private let finder: CameraFinder
    /// Available after `findCameras`.
    public private(set) var reconstruction: Reconstruction?
    /// Seconds per part so far, and what was found along the way.
    public private(set) var timings: [(part: String, seconds: Double)] = []
    public var log: [String] { finder.log + lidarLog + searchLog + pictureLog }
    private var lidarLog: [String] = []
    private var searchLog: [String] = []
    private var pictureLog: [String] = []
    /// Bytes of photos to train on that may stay in memory. More go to the disk, but never on phones, which train on few and small ones.
    var mostPictureMemory = SplatJob.usualPictureMemory
    public var guesses: [(photo: Int, camera: Camera)] { finder.guesses }

    /// With `known` cameras, those are used instead of looking for them.
    public init(
        device: MTLDevice, photos: [PhotoInfo], model: URL, settings: SplatSettings = SplatSettings(), known: Reconstruction? = nil
    ) throws
    {
        guard #available(iOS 18, *) else
        {
            throw GossamerError.unsupportedDevice("Making splats needs iOS 18.")
        }
        gpu = try GPU(device: device)
        self.settings = settings
        self.known = known
        self.photos = PhotoSet(photos, processor: try ImageProcessor(gpu: gpu))
        var finding = CameraFinder.Settings()
        finding.matches = settings.matches
        finding.retries = settings.retries
        finding.core = settings.core
        finding.matchingSize = settings.matchingSize
        finding.usesMotion = settings.usesMotion
        finding.usesPoses = settings.usesMotion && settings.usesPoses
        finder = try CameraFinder(device: device, model: model, settings: finding, photos: photos, isNeeded: known == nil)
        estimate = Estimate(photos: photos, longestSide: settings.longestSide, matches: settings.matches, training: settings.training, isPlaced: known != nil)
    }

    private static var usualPictureMemory: Int
    {
        #if os(macOS)
        Int(ProcessInfo.processInfo.physicalMemory / 8)
        #else
        .max
        #endif
    }

    private let known: Reconstruction?
    private var estimate: Estimate

    /// Steps 1 and 2. The result does not depend on the training size, so it can be reused. `watch` sees the
    /// cameras as they are found.
    public func findCameras(_ report: @escaping (SplatProgress) throws -> Void = { _ in }, watch: ((PreviewScene) -> Void)? = nil) throws
        -> Reconstruction
    {
        if let known
        {
            return try use(known, report, watch)
        }
        let found = try finder.find(
            photos, guessing: { try report(self.estimate.progress(.findingCameras, $0)) },
            placing: { try report(self.estimate.progress(.placingPhotos, $0)) }, watch: watch)
        timings = finder.timings
        reconstruction = found
        return found
    }

    /// Cameras from a file are compared with the photos first. Those that were found here fit already.
    private func use(
        _ known: Reconstruction, _ report: @escaping (SplatProgress) throws -> Void, _ watch: ((PreviewScene) -> Void)?
    ) throws -> Reconstruction
    {
        let start = Date()
        try report(estimate.progress(.findingCameras, 0))
        watch?(PreviewScene(known))
        let found = known.needsCheck ? try CameraCheck(gpu: gpu).run(known) { try images($0) } : known
        gpu.forget()
        timings = known.needsCheck ? [("check cameras", Date().timeIntervalSince(start))] : []
        reconstruction = found
        return found
    }

    private func images(_ chosen: [Int]) throws -> [PixelImage]
    {
        var images: [PixelImage] = []
        try photos.resized(chosen, longestSide: CameraCheck.size) { images += $0.map(\.image) }
        return images
    }

    /// The photos to keep out of training: every 8th placed one of each camera, or none if the settings don't ask for it.
    public func heldOut(_ found: Reconstruction) -> Set<Int>
    {
        guard settings.holdsOut else
        {
            return []
        }
        let lenses = PhotoInfo.lenses(photos.infos)
        let placed = found.shots.map(\.photo).sorted()
        let photosOfLens = Dictionary(grouping: PhotoInfo.wholePhotos(photos.infos, among: placed), by: { lenses[$0[0]] })
        return Set(photosOfLens.values.flatMap { wholePhotos in wholePhotos.indices.filter { $0 % 8 == 4 }.flatMap { wholePhotos[$0] } })
    }

    /// A trainer for the photos whose cameras are known, with their lenses corrected. `holdOut` photos are prepared too, but
    /// left out of training.
    public func makeTrainer(_ found: Reconstruction, holdOut: Set<Int> = []) throws -> (trainer: Trainer, held: [HeldPhoto])
    {
        let start = Date()
        let shots = Dictionary(uniqueKeysWithValues: found.shots.map { ($0.photo, $0) })
        let lenses = PhotoInfo.lenses(photos.infos)
        let exposures = relativeExposures(found)
        var ready: [TrainingPhoto] = []
        var held: [HeldPhoto] = []
        var sources: [String: Int] = [:]
        let ideal = shots.mapValues(\.straightCamera)
        let lidar = settings.usesLidar ? try Lidar(photos.infos, found, ideal: ideal) : nil
        var pictures: [Int: PixelImage] = [:] // Of those with depth
        let file = lidar == nil ? try pictureFile(ready: shots.values.filter { !holdOut.contains($0.photo) }) : nil
        // In order, so that a saved splat finds each photo where it was.
        try photos.process(found.shots.map(\.photo).sorted(), lens: { shots[$0]!.fisheye }, { self.view(shots[$0]!) }) { batch in
            for (i, image) in batch
            {
                let shot = shots[i]!
                let info = self.photos.infos[i]
                let camera = shot.straightCamera.resized(width: image.width, height: image.height)
                let fisheye = shot.fisheye.map { (side: info.cut!.side, lens: $0) }
                if holdOut.contains(i)
                {
                    let part = fisheye.map { PPISP.Part(camera, $0.side, of: $0.lens) } ?? .init()
                    held.append(HeldPhoto(image: image, camera: camera, lens: lenses[i], exposure: exposures[i] ?? 0, part: part))
                    continue
                }
                let source = sources[info.source] ?? sources.count
                sources[info.source] = source
                if lidar?.maps[i] != nil
                {
                    pictures[i] = image
                }
                let stored = try file.map { try store(image, in: $0) }
                ready.append(
                    TrainingPhoto(
                        image: stored == nil ? image : nil, camera: camera, lens: lenses[i], exposure: exposures[i] ?? 0, gain: shot.gain, source: source,
                        fisheye: fisheye, stored: stored ?? []))
            }
        }
        photos.forget()
        guard ready.count >= 2 else
        {
            throw GossamerError.scene(
                "Gossamer could place too few of these photos. Take more of them, with a small step between one and the next")
        }
        let trainer = try makeTrainer(ready, found.points, lidar, pictures)
        trainer.origin = found.origin
        timings.append(("prepare photos", Date().timeIntervalSince(start)))
        return (trainer, held)
    }

    /// Where to keep the photos to train on if they would take too much memory. Nil if they fit, or if the disk is full as well.
    private func pictureFile(ready shots: [Reconstruction.Shot]) throws -> PictureFile?
    {
        let pixels = shots.reduce(0) { sum, shot in
            let size = photos.size(shot.photo, longestSide: settings.longestSide)
            return sum + size.width * size.height
        }
        let bytes = pixels * 4 * 21 / 16 // With 1/2 and 1/4 size
        guard bytes > mostPictureMemory else
        {
            return nil
        }
        let gigabytes = String(format: "%.1f GB", Double(bytes) / 1e9)
        guard PictureFile.hasRoom(for: bytes) else
        {
            pictureLog = ["photos take \(gigabytes) of memory, for the disk is too full to keep them there"]
            return nil
        }
        pictureLog = ["keeps \(gigabytes) of photos on the disk while training"]
        return try PictureFile(device: gpu.device)
    }

    /// At 1/1, 1/2 and 1/4 size
    private func store(_ image: PixelImage, in file: PictureFile) throws -> [StoredPicture]
    {
        try autoreleasepool {
            try [image] + [2, 4].map { try photos.processor.shrink([image], by: $0)[0] }
        }.map { try file.store($0) }
    }

    /// Points where matching found none. Nil pictures are on the disk, where looking at them so often would take too long.
    private func searchDepth(_ ready: [TrainingPhoto], _ matched: [ColmapScene.Point]) throws -> [ColmapScene.Point]
    {
        guard settings.searchesDepth, ready.allSatisfy({ $0.image != nil }) else
        {
            return []
        }
        let search = try DepthSearch(gpu: gpu, processor: photos.processor)
        let points = try search.points(ready, matched: matched)
        searchLog = search.log.isEmpty ? [] : [search.log]
        return points
    }

    /// Adds what LiDAR measured, if anything.
    private func makeTrainer(_ ready: [TrainingPhoto], _ matched: [ColmapScene.Point], _ lidar: Lidar?, _ pictures: [Int: PixelImage])
        throws
        -> Trainer
    {
        var options = settings.training
        guard let lidar, !pictures.isEmpty else
        {
            let points = try matched + searchDepth(ready, matched)
            return try Trainer(gpu: gpu, photos: ready, splats: initialSplats(points), motion: nil, depths: [], options: options)
        }
        // Most splats should still go where photos ask for them.
        let measured = lidar.points(pictures, limit: min(options.splats ?? 450_000, options.mostSplats ?? .max) / 3)
        options.depth = settings.lidarWeight
        let maps = pictures.keys.sorted().map { lidar.maps[$0]! }
        let counts = "\(measured.count) points besides \(matched.count) matched ones"
        lidarLog = [
            String(format: "LiDAR: \(maps.count) maps, %.3f units per meter, \(counts)", lidar.scale)
                + (lidar.contradicting > 0 ? ", \(lidar.contradicting) maps left out that contradict the others" : "")
        ]
        return try Trainer(gpu: gpu, photos: ready, splats: initialSplats(matched + measured), motion: nil, depths: maps, options: options)
    }

    /// How many stops more light than usual each photo got, or nothing unless all of them tell
    private func relativeExposures(_ found: Reconstruction) -> [Int: Float]
    {
        let stated = found.shots.compactMap { shot in photos.infos[shot.photo].exposure.map { (shot.photo, $0) } }
        guard stated.count == found.shots.count else
        {
            return [:]
        }
        let usual = stated.reduce(0) { $0 + $1.1 } / Double(max(stated.count, 1))
        return Dictionary(uniqueKeysWithValues: stated.map { ($0, Float($1 - usual)) })
    }

    /// How to turn a photo into one without distortion, at the size for training
    private func view(_ shot: Reconstruction.Shot) -> (view: ImageProcessor.View, width: Int, height: Int)
    {
        let size = photos.size(shot.photo, longestSide: settings.longestSide)
        guard shot.distortion != Distortion() else
        {
            return (.crop(origin: .zero, size: [Float(shot.camera.width), Float(shot.camera.height)]), size.width, size.height)
        }
        return (.corrected(camera: shot.camera, distortion: shot.distortion, ideal: shot.straightCamera), size.width, size.height)
    }

    /// Step 3. `report` runs between iterations, where it may also draw.
    public func train(_ trainer: Trainer, _ report: (SplatProgress, TrainingProgress) throws -> Void = { _, _ in }) throws
    {
        let start = Date()
        try trainer.train { p in
            try report(self.estimate.progress(.training, Estimate.trainingTime(Double(p.iteration) / Double(p.iterations))), p)
        }
        timings.append(("train", Date().timeIntervalSince(start)))
    }

    /// Seconds the whole job will take, before it starts.
    public static func estimate(photos: [PhotoInfo], settings: SplatSettings, isPlaced: Bool = false) -> Double
    {
        Estimate(photos: photos, longestSide: settings.longestSide, matches: settings.matches, training: settings.training, isPlaced: isPlaced).total
    }
}
