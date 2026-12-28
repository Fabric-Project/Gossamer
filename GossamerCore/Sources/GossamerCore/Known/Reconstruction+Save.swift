import Foundation
import simd

extension Reconstruction
{
    /// Saves the cameras to a new folder, which COLMAP and tools that read its files can open, and Gossamer without losing anything.
    /// Of `isMoving` ones, `photos` are movies.
    public func save(to folder: URL, photos: [PhotoInfo], isMoving: Bool = false, use: SavedCameras.Use = .init()) throws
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
        try saved(names, photos, isMoving, use, folder).write(to: unfinished)
        if isOld
        {
            _ = try manager.replaceItemAt(folder, withItemAt: unfinished)
        }
        else
        {
            try manager.moveItem(at: unfinished, to: folder)
        }
    }

    private func saved(_ names: [String], _ photos: [PhotoInfo], _ isMoving: Bool, _ use: SavedCameras.Use, _ folder: URL) -> SavedCameras
    {
        var seen = Set<URL>()
        let files = photos.map(\.url).filter { seen.insert($0).inserted }
        return SavedCameras(
            kind: (isMoving ? SplatKind.moving : .still).rawValue, media: files.map { .init($0, from: folder) },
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
