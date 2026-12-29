import Foundation
import simd

extension Reconstruction
{
    /// Saves the cameras to a new folder, which COLMAP and tools that read its files can open, and Gossamer without losing anything.
    /// Of `isMoving` ones, `photos` are movies. A project also has the `splat` that `trainer` made, and may have copies of the photos or movies.
    public func save(
        to folder: URL, photos: [PhotoInfo], isMoving: Bool = false, use: SavedCameras.Use = .init(),
        splat: SavedSplat? = nil, of trainer: Trainer? = nil, copiesMedia: Bool = false
    ) throws
    {
        guard photos.allSatisfy({ $0.cut == nil }) else
        {
            throw GossamerError.scene("cameras of 360° or fisheye pictures can't be saved yet")
        }
        let manager = FileManager.default
        let isOld = manager.fileExists(atPath: folder.path)
        guard !isOld || manager.fileExists(atPath: folder.appending(path: SavedCameras.fileName).path) else
        {
            throw GossamerError.scene("\(folder.lastPathComponent) is already there and holds something else. Choose another name")
        }
        let temporary = try manager.url(for: .itemReplacementDirectory, in: .userDomainMask, appropriateFor: folder, create: true)
        defer { try? manager.removeItem(at: temporary) }
        let unfinished = temporary.appending(path: folder.lastPathComponent)
        let names = PhotoInfo.savedNames(photos, isMoving: isMoving)
        try ColmapSceneWriter(shots: savedShots(names), points: savedPoints).write(to: unfinished)
        let media = Self.media(photos, for: folder, copies: copiesMedia)
        try Self.copy(media, to: unfinished)
        if splat != nil
        {
            try trainer?.writeSplats(to: unfinished)
        }
        var saved = saved(names, isMoving, use)
        saved.media = media.map(\.media)
        saved.splat = splat
        try saved.write(to: unfinished)
        if isOld
        {
            _ = try manager.replaceItemAt(folder, withItemAt: unfinished)
        }
        else
        {
            try manager.moveItem(at: unfinished, to: folder)
        }
    }

    /// Where each photo or movie will be found. Those that are in the folder already stay there.
    private static func media(_ photos: [PhotoInfo], for folder: URL, copies: Bool) -> [(url: URL, media: SavedCameras.Media)]
    {
        var seen = Set<URL>()
        let files = photos.map(\.url).filter { seen.insert($0).inserted }
        let own = folder.resolvingSymlinksInPath().path + "/"
        func inside(_ url: URL) -> String?
        {
            let path = url.resolvingSymlinksInPath().path
            return path.hasPrefix(own) ? String(path.dropFirst(own.count)) : nil
        }
        var taken = Set(files.compactMap(inside))
        let others = files.filter { inside($0) == nil }
        let names = Dictionary(uniqueKeysWithValues: zip(others, PhotoInfo.shortNames(others.map(\.standardizedFileURL.path))))
        return files.map { url in
            if let place = inside(url)
            {
                return (url, .init(url, copiedTo: place))
            }
            guard copies else
            {
                return (url, .init(url, from: folder))
            }
            var place = "Media/" + names[url]!
            var number = 2
            while !taken.insert(place).inserted
            {
                place = "Media \(number)/" + names[url]!
                number += 1
            }
            return (url, .init(url, copiedTo: place))
        }
    }

    /// Takes no time and no room on the same disk, where copies share what they hold.
    private static func copy(_ media: [(url: URL, media: SavedCameras.Media)], to folder: URL) throws
    {
        for (url, media) in media where !media.relative.hasPrefix("..")
        {
            let place = folder.appending(path: media.relative)
            try FileManager.default.createDirectory(at: place.deletingLastPathComponent(), withIntermediateDirectories: true)
            try FileManager.default.copyItem(at: url.resolvingSymlinksInPath(), to: place)
        }
    }

    private func saved(_ names: [String], _ isMoving: Bool, _ use: SavedCameras.Use) -> SavedCameras
    {
        return SavedCameras(
            kind: (isMoving ? SplatKind.moving : .still).rawValue, media: [],
            pictures: shots.map { .init(name: names[$0.photo], support: $0.support, gain: [$0.gain.x, $0.gain.y, $0.gain.z]) },
            leftOut: leftOut.map { names[$0.photo] }, medianError: medianError, leastSupport: leastSupport, placement: origin, use: use)
    }

    /// Where the cameras came from, they go back to.
    private func savedShots(_ names: [String]) -> [KnownCameras.Shot]
    {
        let back = origin?.inverse ?? Placement()
        return shots.map { shot in
            let camera = shot.camera
            let (rotation, translation) = back.applied(rotation: camera.matrix, translation: SIMD3<Double>(camera.translation))
            var lens = KnownLens(
                width: camera.width, height: camera.height, focal: SIMD2<Double>(camera.focal), center: SIMD2<Double>(camera.center))
            lens.radial[0] = Double(shot.distortion.k1)
            lens.radial[1] = Double(shot.distortion.k2)
            return KnownCameras.Shot(
                name: names[shot.photo], rotation: rotation, translation: translation, lens: lens, seen: shot.support, error: nil)
        }
    }

    private var savedPoints: [KnownCameras.Point]
    {
        let back = origin?.inverse ?? Placement()
        return points.map { .init(position: back.applied(to: SIMD3<Double>($0.position)), color: $0.color) }
    }
}
