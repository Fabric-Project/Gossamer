import Foundation
import Metal
import simd

/// Finds the cameras of photos that nothing is known about.
///
/// A network guesses the cameras of all photos, or of 100 evenly spaced ones, and tells which photos look alike. Matching details between those
/// makes the cameras exact, and places all other photos.
public final class CameraFinder
{
    private let load: () throws -> VGGTMu
    /// Only while it is needed, for it takes gigabytes.
    private var network: VGGTMu?
    private let refiner: CameraRefiner
    private let settings: Settings
    /// Seconds per part of the last call, and what was found along the way.
    public private(set) var timings: [(part: String, seconds: Double)] = [], log: [String] = []
    /// The network's cameras of the last call, in pixels of the full photos.
    public private(set) var guesses: [(photo: Int, camera: Camera)] = []

    /// Starts reading the model in the background.
    public init(device: MTLDevice, model: URL, settings: Settings = Settings(), size: Int = 256) throws
    {
        load = { try VGGTMu(device: device, weights: model, size: size) }
        network = try load()
        refiner = try CameraRefiner(device: device)
        self.settings = settings
    }

    /// `guessing` and `placing` get the share of each half that is done, and may throw to stop. `watch` sees what is known so far, whenever
    /// that improves.
    public func find(
        _ photos: PhotoSet, guessing: @escaping (Double) throws -> Void = { _ in }, placing: @escaping (Double) throws -> Void = { _ in },
        watch: ((PreviewScene) -> Void)? = nil
    ) throws -> Reconstruction
    {
        let infos = photos.infos
        guard infos.count >= 3 else
        {
            throw GossamerError.scene("Gossamer needs at least 3 photos")
        }
        timings = []
        log = []
        let (chosen, embeddings) = try guess(photos, guessing)
        let rigs = Self.rigs(infos)
        let shots = shots(photos, rigs)
        let show = { (cameras: [(photo: Int, camera: Camera)], points: [ColmapScene.Point]) in
            if let watch, let scene = Self.preview(cameras, points)
            {
                watch(scene)
            }
        }
        show(guesses, [])
        let pairs = CameraRefiner.similar(embeddings, core: chosen, neighbors: settings.neighbors, apart: rigs)
        let found = try refiner.refine(
            shots, pairs: pairs, bends: true, count: settings.matches, retries: settings.retries, progress: placing,
            watch: { cameras, points in show(infos.indices.compactMap { i in cameras[i].map { (i, $0) } }, points) }
        ) { try photos.resized(Array(infos.indices), longestSide: self.settings.matchingSize, $0) }
        timings += refiner.timings
        log = refiner.log
        return reconstruction(found, infos)
    }

    /// Asks the network for the cameras of some photos, which go to `guesses`, and for what each photo looks like.
    private func guess(_ photos: PhotoSet, _ guessing: @escaping (Double) throws -> Void) throws -> (chosen: [Int], embeddings: [[Float]])
    {
        let infos = photos.infos
        // Of a panorama or fisheye photo, only the front
        let able = infos.indices.filter { infos[$0].cut.map { $0.side == .front } ?? true }
        let start = Date()
        var running = Optional(try network ?? load())
        network = nil
        let (crops, input) = Self.crops(infos, able, running!)
        var images: [PixelImage] = []
        try photos.process(
            Array(infos.indices), { (.crop(origin: crops[$0].origin, size: crops[$0].size), input.width, input.height) }
        ) { batch in
            try guessing(0.1 * Double(images.count) / Double(infos.count))
            images += batch.map(\.image)
        }
        timings.append(("read photos", Date().timeIntervalSince(start)))
        let core = min(settings.core ?? VGGTMu.typicalCount, able.count)
        let chosen = (0..<core).map { able[$0 * able.count / core] }
        try Interruption.check()
        let (predictions, embeddings) = try running!.predict(images, chosen: chosen) { try guessing(0.1 + 0.9 * $0) }
        timings += running!.timings
        running = nil
        // From the network's image to the whole photo
        let size = SIMD2(Float(input.width), Float(input.height))
        guesses = zip(chosen, predictions).map { photo, prediction in
            let info = infos[photo]
            let camera = Camera(
                rotation: prediction.camera.rotation, translation: prediction.camera.translation,
                focal: prediction.camera.focal * crops[photo].size / size, center: [Float(info.width) / 2, Float(info.height) / 2],
                width: info.width, height: info.height)
            return (photo, camera)
        }
        return (chosen, embeddings)
    }

    /// The network sees all photos in the most common shape. Others lose their outer parts.
    private static func crops(_ infos: [PhotoInfo], _ able: [Int], _ network: VGGTMu) -> (
        crops: [(origin: SIMD2<Float>, size: SIMD2<Float>)], input: (width: Int, height: Int)
    )
    {
        let shapes = Dictionary(grouping: able.map { infos[$0] }) { SIMD2($0.width, $0.height) }
        let common = shapes.max { ($0.value.count, $0.key.x) < ($1.value.count, $1.key.x) }!.key
        let input = network.inputSize(width: common.x, height: common.y)
        let limits = VGGTMu.shapes
        let shape = min(max(Double(common.y) / Double(common.x), limits.lowerBound), limits.upperBound)
        return (infos.map { VGGTMu.crop(width: $0.width, height: $0.height, to: input, shape: shape) }, input)
    }

    /// A number for each photo that was cut into sides, the same for all of its sides
    private static func rigs(_ infos: [PhotoInfo]) -> [Int?]
    {
        var numbers: [String: Int] = [:]
        return infos.map { info in
            guard info.cut != nil else
            {
                return nil
            }
            let number = numbers[info.source] ?? numbers.count
            numbers[info.source] = number
            return number
        }
    }

    /// How much smaller the photo that a side was cut from is where details are matched
    private func scale(_ info: PhotoInfo) -> Float
    {
        min(1, Float(settings.matchingSize) / Float(info.cut?.largest ?? 1))
    }

    /// What is known of all photos before matching, at the size where details are matched
    private func shots(_ photos: PhotoSet, _ rigs: [Int?]) -> [CameraRefiner.Shot]
    {
        let infos = photos.infos
        let (lenses, focals) = Self.lenses(infos, guesses)
        let sizes = infos.indices.map { photos.size($0, longestSide: settings.matchingSize) }
        var shots = infos.indices.map { i -> CameraRefiner.Shot in
            let info = infos[i]
            let center = info.cut?.center ?? [Float(info.width) / 2, Float(info.height) / 2]
            let whole = Camera(focal: focals[i], center: center, width: info.width, height: info.height)
            return .init(
                url: info.url, start: nil, guess: whole.resized(width: sizes[i].width, height: sizes[i].height), lens: lenses[i],
                rig: rigs[i], turn: info.cut?.side.turn ?? matrix_identity_float3x3, fisheye: info.cut?.fisheye?.scaled(scale(info)))
        }
        for (i, camera) in guesses
        {
            shots[i].start = camera.resized(width: sizes[i].width, height: sizes[i].height)
        }
        // Of a panorama or fisheye photo, the network places the front. The other sides follow from it.
        let fronts = Dictionary(uniqueKeysWithValues: guesses.compactMap { i, _ in rigs[i].map { ($0, shots[i].start!) } })
        for i in infos.indices
        {
            if let rig = rigs[i], let front = fronts[rig]
            {
                shots[i].start = Self.turned(front, shots[i].turn, like: shots[i].guess)
            }
        }
        return shots
    }

    /// The camera of a side that is turned from the front
    private static func turned(_ front: Camera, _ turn: simd_float3x3, like guess: Camera) -> Camera
    {
        let rows = (turn * simd_float3x3(rows: [front.rotation.0, front.rotation.1, front.rotation.2])).transpose
        return Camera(
            rotation: (rows[0], rows[1], rows[2]), translation: turn * front.translation, focal: guess.focal, center: guess.center,
            width: guess.width, height: guess.height)
    }

    /// Upright, and in pixels of the full photos
    private func reconstruction(_ found: CameraRefiner.Result, _ infos: [PhotoInfo]) -> Reconstruction
    {
        let level = Self.leveling(found.views.map(\.camera), found.points.map(\.position))
        let shots = found.photos.enumerated().map { k, photo -> Reconstruction.Shot in
            let info = infos[photo]
            var fisheye = found.fisheyes[k]?.scaled(1 / scale(info))
            fisheye?.width = info.lens.width
            fisheye?.height = info.lens.height
            return .init(
                photo: photo, camera: level.applied(to: found.views[k].camera).resized(width: info.width, height: info.height),
                distortion: found.distortions[k], fisheye: fisheye, gain: found.gains[k], support: found.support[k])
        }
        let points = found.points.map { point in
            var point = point
            point.position = level.applied(to: point.position)
            return point
        }
        return Reconstruction(shots: shots, points: points, leftOut: found.leftOut, medianError: found.medianError)
    }

    /// Upright, and about where and as large as the result will be, so that the view stays steady while it is worked on.
    private static func preview(_ cameras: [(photo: Int, camera: Camera)], _ points: [ColmapScene.Point]) -> PreviewScene?
    {
        guard cameras.count >= 2 else
        {
            return nil
        }
        let own = cameras.map(\.camera)
        let focus = Orbit(at: own[0], among: own).target
        var level = leveling(own, points.isEmpty ? [focus] : points.map(\.position))
        let some = stride(from: 0, to: points.count, by: max(points.count / 200, 1)).map { points[$0].position }
        // Without knowing which camera sees which point, distances to all of them are close enough.
        let depths = own.flatMap { c in
            some.isEmpty ? [simd_distance(c.position, focus)] : [PoseComparison.median(some.map { simd_distance(c.position, $0) })]
        }
        let scale = 5 / max(PoseComparison.median(depths), 1e-6)
        level = Similarity(scale: scale, rotation: level.rotation, translation: level.translation * scale)
        return PreviewScene(
            shots: cameras.map { .init(photo: $0.photo, camera: level.applied(to: $0.camera)) },
            points: points.map {
                var p = $0
                p.position = level.applied(to: p.position)
                return p
            })
    }

    /// A number per photo that says which lens took it, and a guess of its focal lengths in pixels.
    static func lenses(_ infos: [PhotoInfo], _ guesses: [(photo: Int, camera: Camera)]) -> (numbers: [Int], focals: [SIMD2<Float>])
    {
        let numbers = PhotoInfo.lenses(infos)
        func diagonal(_ i: Int) -> Float
        {
            simd_length(SIMD2(Float(infos[i].width), Float(infos[i].height)))
        }
        // Focal length over image diagonal, and over what the file says it is for a full-frame camera.
        let relative = guesses.map { ($0.camera.focal.x + $0.camera.focal.y) / 2 / diagonal($0.photo) }
        let corrections = zip(guesses, relative).compactMap { guess, value -> Float? in
            let stated = infos[guess.photo].lens.focalLength35
            return stated > 0 ? value / Float(stated) : nil
        }
        let focals = infos.indices.map { i -> SIMD2<Float> in
            if let cut = infos[i].cut
            {
                return SIMD2(repeating: cut.focal)
            }
            let own = zip(guesses, relative).filter { numbers[$0.0.photo] == numbers[i] }.map(\.1)
            let stated = infos[i].lens.focalLength35
            let value =
                !own.isEmpty
                ? PoseComparison.median(own)
                : stated > 0 && !corrections.isEmpty
                    ? Float(stated) * PoseComparison.median(corrections)
                    : PoseComparison.median(relative)
            return SIMD2(repeating: value * diagonal(i))
        }
        return (numbers, focals)
    }

    /// Turns a scene so that up in the photos is up in it (-y, as in COLMAP's cameras), with its middle at the origin.
    private static func leveling(_ cameras: [Camera], _ points: [SIMD3<Float>]) -> Similarity
    {
        let down = cameras.map(\.rotation.1).reduce(.zero, +) / Float(cameras.count)
        // Photos taken in all directions have no common up.
        let turn = simd_length(down) > 0.3 ? simd_quatf(from: simd_normalize(down), to: [0, 1, 0]) : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        let middle = SIMD3((0..<3).map { k in PoseComparison.median(points.map { $0[k] }) })
        return Similarity(scale: 1, rotation: turn, translation: -turn.act(middle))
    }
}
