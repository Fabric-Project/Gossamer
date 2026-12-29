import CoreMedia
import Foundation
import simd

/// What LiDAR measured along with the frames of a capture, in the units of a reconstruction, which don't know meters.
///
/// An iPhone 14 Pro's LiDAR is right to 1% or so from 0.7 m on. What is closer it reports as anything from 0.7 m to several times too far, and it doesn't
/// tell. But nothing can be in front of what it saw, so where matched points are, it was wrong.
struct Lidar
{
    /// In meters. Phones guess beyond.
    static let farthest: Float = 5
    /// Meters between points at least, and how far a map may differ from all the others
    private static let cell: Float = 0.02, tolerance: Float = 0.1

    /// By photo. Each belongs to the photo's camera without its lens's distortion.
    private(set) var maps: [Int: DepthMap] = [:]
    /// Units per meter
    let scale: Float
    /// How many maps didn't fit the points, because the camera or the moment is wrong
    let contradicting: Int

    /// Nil without LiDAR, or if it doesn't fit the points at any scale. `ideal` are the cameras without distortion.
    init?(_ photos: [PhotoInfo], _ found: Reconstruction, ideal: [Int: Camera]) throws
    {
        var raw: [Int: DepthMap] = [:]
        for (url, shots) in Dictionary(
            grouping: found.shots.filter { photos[$0.photo].time != nil && photos[$0.photo].cut == nil }, by: { photos[$0.photo].url })
        {
            guard let file = CaptureFile(url), file.depth != nil else
            {
                continue
            }
            // It sits next to the first camera, and matches only that one's pictures.
            let shots = shots.filter { photos[$0.photo].track ?? file.videos[0] == file.videos[0] }
            for (shot, picture) in zip(shots, try file.depths(at: shots.map { photos[$0.photo].time! }))
            {
                if let picture
                {
                    raw[shot.photo] = Self.map(picture, shot, ideal: ideal[shot.photo]!)
                }
            }
        }
        try self.init(raw, points: found.points.map(\.position))
    }

    /// `maps` are in meters.
    init?(_ maps: [Int: DepthMap], points: [SIMD3<Float>]) throws
    {
        let ratios = maps.mapValues { map in map.ratios(points).map(\.ratio).filter(\.isFinite) }
        guard let scale = DepthMap.commonRatio(maps.keys.sorted().flatMap { ratios[$0]! }) else
        {
            return nil
        }
        let checked = try concurrentMap(maps.count) { [order = maps.keys.sorted()] k -> (Int, DepthMap)? in
            var map = maps[order[k]]!
            for k in map.values.indices
            {
                map.values[k] *= scale
            }
            map.values = Self.believable(map, points)
            guard map.values.contains(where: \.isFinite) else
            {
                return nil
            }
            // Too few points to tell is no contradiction.
            return DepthMap.commonRatio(map.ratios(points).map(\.ratio).filter(\.isFinite)).map { abs($0 - 1) < Self.tolerance } ?? true
                ? (order[k], map) : nil
        }
        self.maps = Dictionary(uniqueKeysWithValues: checked.compactMap { $0 })
        self.scale = scale
        contradicting = maps.count - self.maps.count
        if self.maps.isEmpty
        {
            return nil
        }
    }

    /// The values of `map` without the parts that most points nearby are in front of. Points behind say nothing, for something may hide them.
    private static func believable(_ map: DepthMap, _ points: [SIMD3<Float>]) -> [Float]
    {
        let (w, h) = (map.camera.width, map.camera.height)
        let tile = max(w, h) / 40
        let reach = Float(max(w, h)) / 16
        // Per tile, how many more agree than are in front
        let columns = (w + tile - 1) / tile
        let rows = (h + tile - 1) / tile
        var votes = [Float](repeating: 0, count: columns * rows)
        var values = map.values
        for p in points
        {
            let z = simd_dot(map.camera.rotation.2, p) + map.camera.translation.z
            guard z > 0, let at = map.camera.project(p), at.x >= 0, at.y >= 0, at.x < Float(w), at.y < Float(h),
                case let seen = map.values[Int(at.y) * w + Int(at.x)], seen.isFinite, z < seen * 1.05
            else
            {
                continue
            }
            votes[Int(at.y) / tile * columns + Int(at.x) / tile] += z > seen * 0.95 ? 1 : -1
        }
        let voters = votes.indices.filter { votes[$0] != 0 }
        let all = votes.reduce(0, +)
        for y in 0..<rows
        {
            for x in 0..<columns
            {
                var sum = all * 1e-3 // Decides only where no points are near
                for k in voters
                {
                    let far = SIMD2(Float(k % columns - x), Float(k / columns - y)) * Float(tile) / reach
                    sum += votes[k] * exp(-simd_length_squared(far) / 2)
                }
                guard sum < 0 else
                {
                    continue
                }
                for j in y * tile..<min((y + 1) * tile, h)
                {
                    for i in x * tile..<min((x + 1) * tile, w)
                    {
                        values[j * w + i] = .infinity
                    }
                }
            }
        }
        return values
    }

    /// What stands still in several pictures: per pixel, the middle of what was measured there. Unknown where that was less than every third time.
    static func still(_ pictures: [DepthPicture]) -> DepthPicture?
    {
        guard var result = pictures.first, pictures.allSatisfy({ $0.width == result.width && $0.height == result.height }) else
        {
            return nil
        }
        for k in result.meters.indices
        {
            let known = pictures.map { $0.meters[k] }.filter(\.isFinite).sorted()
            result.meters[k] = known.count * 3 > pictures.count ? known[known.count / 2] : .infinity
        }
        return result
    }

    /// As the camera would see it without distortion. Leaves out what is far, and edges, where a pixel sees both what is near and what is behind.
    static func map(_ picture: DepthPicture, _ shot: Reconstruction.Shot, ideal: Camera) -> DepthMap?
    {
        let (w, h) = (picture.width, picture.height)
        let size = SIMD2(Float(shot.camera.width), Float(shot.camera.height))
        // Else it doesn't show the same as the video.
        guard abs(Float(w) / Float(h) / (size.x / size.y) - 1) < 0.03 else
        {
            return nil
        }
        let camera = ideal.resized(width: w, height: h)
        let scale = SIMD2(Float(w), Float(h)) / size
        var values = [Float](repeating: .infinity, count: w * h)
        for y in 0..<h
        {
            for x in 0..<w
            {
                let ray = (SIMD2(Float(x) + 0.5, Float(y) + 0.5) - camera.center) / camera.focal
                let at = (shot.distortion.apply(ray) * shot.camera.focal + shot.camera.center) * scale
                let (i, j) = (Int(at.x.rounded(.down)), Int(at.y.rounded(.down)))
                guard i > 0, j > 0, i < w - 1, j < h - 1 else
                {
                    continue
                }
                let k = j * w + i
                let z = picture.meters[k]
                guard z < farthest,
                    [k - 1, k + 1, k - w, k + w].allSatisfy({
                        let near = picture.meters[$0]
                        return max(near, z) < 1.05 * min(near, z)
                    })
                else
                {
                    continue
                }
                values[y * w + x] = z
            }
        }
        return DepthMap(camera: camera, values: values)
    }

    /// Evenly spread points on what it saw, at most about `limit`. `pictures` are what the cameras saw, by photo.
    func points(_ pictures: [Int: PixelImage], limit: Int) -> [ColmapScene.Point]
    {
        var points: [ColmapScene.Point] = []
        var taken = Set<SIMD3<Int32>>()
        var cell = Self.cell * scale
        func add(_ new: [ColmapScene.Point])
        {
            points += new.filter { taken.insert(SIMD3<Int32>(($0.position / cell).rounded(.down))).inserted }
        }
        for i in maps.keys.sorted()
        {
            guard let picture = pictures[i] else
            {
                continue
            }
            add(maps[i]!.points(picture))
            while points.count > limit
            {
                cell *= 1.3
                let all = points
                points = []
                taken = []
                add(all)
            }
        }
        return points
    }
}
