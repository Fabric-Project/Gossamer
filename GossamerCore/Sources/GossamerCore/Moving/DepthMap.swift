import Foundation
import simd

/// Depth of what one camera sees, and points on it. Few cameras leave much of a room seen by only one of them, where matching finds
/// nothing.
struct DepthMap: Sendable
{
    /// Pixels between points, of a picture 1920 wide. Closer together than `cell`, only one stays.
    private static let step: Float = 8, cell: Float = 0.04

    /// As large as `values`
    var camera: Camera
    var values: [Float]
    /// Whether each pixel shows somebody, or empty
    var people: [Bool] = []
    /// See `TrainingPhoto.pose`.
    var pose: Int?
    /// See `TrainingPhoto.clock`.
    var clock: Int?

    /// `isSolid` says where somebody surely is, from 0 to 1 across and down.
    mutating func markPeople(_ isSolid: (SIMD2<Float>) -> Bool)
    {
        let w = camera.width
        let h = camera.height
        people = (0..<w * h).map { isSolid(SIMD2((Float($0 % w) + 0.5) / Float(w), (Float($0 / w) + 0.5) / Float(h))) }
    }

    func depth(at place: SIMD2<Float>) -> Float
    {
        let (w, h) = (camera.width, camera.height)
        let x = min(max(place.x - 0.5, 0), Float(w) - 1.001)
        let y = min(max(place.y - 0.5, 0), Float(h) - 1.001)
        let (i, j) = (Int(x), Int(y))
        let (a, b) = (x - Float(i), y - Float(j))
        let k = j * w + i
        return (values[k] * (1 - a) + values[k + 1] * a) * (1 - b) + (values[k + w] * (1 - a) + values[k + w + 1] * a) * b
    }

    /// How far the map is off at `points`, as their depth divided by the map's. Points that it doesn't show are left out.
    func ratios(_ points: [SIMD3<Float>]) -> [(ratio: Float, depth: Float)]
    {
        points.compactMap { p in
            let z = simd_dot(camera.rotation.2, p) + camera.translation.z
            guard z > 0.3, let at = camera.project(p), at.x >= 0, at.y >= 0, at.x < Float(camera.width), at.y < Float(camera.height) else
            {
                return nil
            }
            return (z / depth(at: at), z)
        }
    }

    /// Makes maps as large as matched points say, all by the same factor: a factor each would make them disagree. Many points are hidden
    /// behind what a camera sees, so what counts is where ratios are densest, not their middle. Also cuts off what is much farther away
    /// than any point, where nothing says how far. Leaves the maps alone if ratios don't agree.
    static func fit(_ maps: inout [DepthMap], to points: [SIMD3<Float>]) -> Float
    {
        let found = maps.map { $0.ratios(points) }
        let scale = commonRatio(found.flatMap { $0.map(\.ratio) }) ?? 1
        for i in maps.indices
        {
            let depths = found[i].map(\.depth).sorted()
            let far = depths.count < 20 ? .infinity : depths[depths.count * 99 / 100] * 1.3
            for k in maps[i].values.indices
            {
                let z = maps[i].values[k] * scale
                maps[i].values[k] = z > far ? .infinity : z
            }
        }
        return scale
    }

    /// Makes maps as large as others of the same cameras, all by the same factor. `counts` says for which map and pixel both show the same.
    static func fit(_ maps: inout [DepthMap], to others: [DepthMap], where counts: (Int, SIMD2<Float>) -> Bool)
    {
        var ratios: [Float] = []
        for (i, map) in maps.enumerated()
        {
            for y in stride(from: 2, to: map.camera.height, by: 4)
            {
                for x in stride(from: 2, to: map.camera.width, by: 4)
                {
                    let k = y * map.camera.width + x
                    let z = others[i].values[k]
                    if z.isFinite, counts(i, SIMD2((Float(x) + 0.5) / Float(map.camera.width), (Float(y) + 0.5) / Float(map.camera.height)))
                    {
                        ratios.append(z / map.values[k])
                    }
                }
            }
        }
        guard let scale = commonRatio(ratios) else
        {
            return
        }
        for i in maps.indices
        {
            let far = others[i].values.filter(\.isFinite).max() ?? .infinity
            maps[i].values = maps[i].values.map { $0 * scale > far ? .infinity : $0 * scale }
        }
    }

    /// The middle of the 5% wide range that holds the most ratios, or nil if that is less than a tenth of them
    static func commonRatio(_ ratios: [Float]) -> Float?
    {
        let sorted = ratios.filter { $0 > 0 && $0.isFinite }.sorted()
        var best = 0..<0
        var first = 0
        var end = 0
        while first < sorted.count
        {
            while end < sorted.count, sorted[end] <= sorted[first] * 1.05
            {
                end += 1
            }
            if end - first > best.count
            {
                best = first..<end
            }
            first += 1
        }
        return best.count >= max(20, sorted.count / 10) ? sorted[(best.lowerBound + best.upperBound) / 2] : nil
    }

    /// What `Trainer` compares splats with: per pixel the nearness and what is there, see `Loss.encodeDepthGradient`, and the depth whose nearness is 1. Edges don't count, where
    /// maps slide from one depth to the other.
    func target() -> (values: [SIMD2<Float16>], nearness: Float)?
    {
        let known = values.filter(\.isFinite).sorted()
        let (w, h) = (camera.width, camera.height)
        guard !known.isEmpty else
        {
            return nil
        }
        let middle = known[known.count / 2]
        var result = [SIMD2<Float16>](repeating: .zero, count: w * h)
        for y in 1..<h - 1
        {
            for x in 1..<w - 1
            {
                let k = y * w + x
                let z = values[k]
                let around = [values[k - 1], values[k + 1], values[k - w], values[k + w]]
                if z.isFinite, around.allSatisfy({ max($0, z) < 1.05 * min($0, z) })
                {
                    result[k] = [Float16(middle / z), people.isEmpty || !people[k] ? 1 : 2]
                }
            }
        }
        return (result, middle)
    }

    /// Moves this towards `measured`, a map of the same camera at any size that needn't know everything. Each pixel moves by as much as this was off nearby,
    /// at about the same depth, so it keeps its own edges and details. Where nothing was measured nearby, it stays. `counts` says where to do so, from 0 to 1
    /// across and down.
    ///
    /// Tried on three takes of an iPhone 14 Pro by hiding a quarter of what LiDAR measured. There, Depth Anything 3 was typically 2.4 to 4.4% off, and 0.7 to 1.1% after this.
    /// `reach` is a share of the longer side, and `like` how much depths may differ, as a share. Both came out best of those tried.
    mutating func ground(
        on measured: DepthMap, reach: Float = 0.1, like: Float = 0.05, where counts: (SIMD2<Float>) -> Bool = { _ in true }
    )
    {
        let (w, h) = (camera.width, camera.height)
        let own = measured.camera
        let cell = reach * Float(max(w, h)) / 2
        let columns = Int(Float(w) / cell) + 1
        let rows = Int(Float(h) / cell) + 1
        // A few places in each cell where both are known: where, how deep, and how far off, the last two as logarithms
        var known = [[(at: SIMD2<Float>, depth: Float, off: Float)]](repeating: [], count: columns * rows)
        let step = cell / 2
        for y in stride(from: step / 2, to: Float(h), by: step)
        {
            for x in stride(from: step / 2, to: Float(w), by: step)
            {
                let share = SIMD2(x / Float(w), y / Float(h))
                let z = values[Int(y) * w + Int(x)]
                let right = measured.values[Int(share.y * Float(own.height)) * own.width + Int(share.x * Float(own.width))]
                if z.isFinite, z > 0, right.isFinite, counts(share)
                {
                    known[Int(y / cell) * columns + Int(x / cell)].append(([x, y], log(z), log(right / z)))
                }
            }
        }
        let near = 1 / (2 * (cell * cell))
        let alike = 1 / (2 * like * like)
        for y in 0..<h
        {
            for x in 0..<w
            {
                let share = SIMD2((Float(x) + 0.5) / Float(w), (Float(y) + 0.5) / Float(h))
                let z = values[y * w + x]
                guard z.isFinite, z > 0, counts(share) else
                {
                    continue
                }
                let at = SIMD2(Float(x) + 0.5, Float(y) + 0.5)
                let depth = log(z)
                let (i, j) = (Int(at.x / cell), Int(at.y / cell))
                var sum: Float = 0
                var weight: Float = 0.5
                for b in max(j - 2, 0)...min(j + 2, rows - 1)
                {
                    for a in max(i - 2, 0)...min(i + 2, columns - 1)
                    {
                        for k in known[b * columns + a]
                        {
                            let far = simd_distance_squared(k.at, at) * near + (k.depth - depth) * (k.depth - depth) * alike
                            if far < 8
                            {
                                let w = exp(-far)
                                sum += w * k.off
                                weight += w
                            }
                        }
                    }
                }
                values[y * w + x] = z * exp(sum / weight)
            }
        }
    }

    /// `picture` is what the camera saw, at any size. `isHidden` says where that isn't the room, from 0 to 1 across and down.
    func points(_ picture: PixelImage, isHidden: (SIMD2<Float>) -> Bool = { _ in false }) -> [ColmapScene.Point]
    {
        let step = Self.step * Float(max(camera.width, camera.height)) / 1920
        let colors = picture.pixels.array(of: SIMD4<UInt8>.self, count: picture.width * picture.height)
        let size = SIMD2(Float(camera.width), Float(camera.height))
        var result: [ColmapScene.Point] = []
        for y in stride(from: step / 2, to: size.y, by: step)
        {
            for x in stride(from: step / 2, to: size.x, by: step)
            {
                let z = depth(at: [x, y])
                let share = SIMD2(x, y) / size
                guard z.isFinite, !isHidden(share) else
                {
                    continue
                }
                let ray = SIMD3((SIMD2(x, y) - camera.center) / camera.focal, 1) * z - camera.translation
                let r = camera.rotation
                let c = colors[Int(share.y * Float(picture.height)) * picture.width + Int(share.x * Float(picture.width))]
                result.append(.init(position: r.0 * ray.x + r.1 * ray.y + r.2 * ray.z, color: SIMD3(c.x, c.y, c.z)))
            }
        }
        return result
    }

    static func thinned(_ points: [ColmapScene.Point]) -> [ColmapScene.Point]
    {
        var taken = Set<SIMD3<Int32>>()
        return points.filter { taken.insert(SIMD3<Int32>(($0.position / cell).rounded(.down))).inserted }
    }
}
