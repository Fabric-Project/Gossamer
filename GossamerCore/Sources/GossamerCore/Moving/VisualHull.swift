import simd

/// Where whoever moves is, from their silhouettes in all cameras: the space that every camera sees them in front of.
struct VisualHull: Sendable
{
    /// The longer side of silhouettes. Everything below is in their pixels.
    static let longestSide = 960

    /// For silhouettes, without distortion.
    let cameras: [Camera]
    /// Where to look.
    let low, high: SIMD3<Float>
    /// Cells along each side
    var cells = 160

    init(_ cameras: [Camera], around points: [SIMD3<Float>])
    {
        self.cameras = cameras
        var low = cameras[0].position
        var high = cameras[0].position
        for c in cameras
        {
            low = simd_min(low, c.position)
            high = simd_max(high, c.position)
        }
        for axis in 0..<3 where !points.isEmpty
        { // A few points may be far off
            let values = points.map { $0[axis] }.sorted()
            low[axis] = min(low[axis], values[values.count / 50])
            high[axis] = max(high[axis], values[values.count - 1 - values.count / 50])
        }
        self.low = low
        self.high = high
    }

    /// At most `limit` points per moment on the surface of whoever moves, with their colors.
    func surfaces(_ moments: [[Silhouette]], limit: Int, _ gpu: MovingGPU) throws -> [[(position: SIMD3<Float>, color: SIMD3<UInt8>)]]
    {
        // Three cameras must see a cell, or a third of many.
        let n = cells
        let needed = max(3, Int((0.36 * Float(cameras.count)).rounded()))
        let points = try moments.enumerated().map { seed, views -> [SIMD3<Float>] in
            guard var (shell, origin, step) = try gpu.surface(cameras, views.map(\.mask), low: low, high: high, cells: n, needed: needed)
            else
            {
                return []
            }
            if shell.count > limit
            {
                var random = SeededRandom(state: UInt64(seed))
                shell.shuffle(using: &random)
                shell.removeLast(shell.count - limit)
            }
            return shell.map { i in origin + SIMD3(Float(i / (n * n)), Float(i / n % n), Float(i % n)) * step }
        }
        return try concurrentMap(moments.count) { k in zip(points[k], colors(points[k], moments[k])).map { ($0, $1) } }
    }

    /// The middle one of what the cameras see at each point, leaving out those that see something else in front of it. Points are on the
    /// edge of some silhouettes, where the room may show. Better than that is what hides them, for it is part of somebody too.
    private func colors(_ points: [SIMD3<Float>], _ views: [Silhouette]) -> [SIMD3<UInt8>]
    {
        let side = 4 // Pixels among which the nearest point hides the others
        var sure = [[SIMD4<UInt8>]](repeating: [], count: points.count)
        var hidden = sure
        var edge = sure
        for (camera, view) in zip(cameras, views)
        {
            let columns = view.width / side + 1
            var near = [Float](repeating: .infinity, count: columns * (view.height / side + 1))
            let places = points.map { p -> (pixel: Int, cell: Int, depth: Float)? in
                let depth = simd_dot(camera.rotation.2, p) + camera.translation.z
                guard let at = camera.project(p), at.x >= 0, at.y >= 0, at.x < Float(view.width), at.y < Float(view.height) else
                {
                    return nil
                }
                let (u, v) = (Int(at.x), Int(at.y))
                let cell = v / side * columns + u / side
                near[cell] = min(near[cell], depth)
                return (v * view.width + u, cell, depth)
            }
            for (i, place) in places.enumerated()
            {
                guard let place else
                {
                    continue
                }
                let color = view.colors[place.pixel]
                let isInFront = place.depth < near[place.cell] + 0.1
                if view.core[place.pixel] == 0
                {
                    edge[i].append(color)
                }
                else if isInFront
                {
                    sure[i].append(color)
                }
                else
                {
                    hidden[i].append(color)
                }
            }
        }
        return points.indices.map { i in
            let colors = !sure[i].isEmpty ? sure[i] : !hidden[i].isEmpty ? hidden[i] : edge[i]
            guard !colors.isEmpty else
            {
                return SIMD3(repeating: 128)
            }
            return SIMD3(
                (0..<3).map { c in
                    let values = colors.map { Int($0[c]) }.sorted()
                    return UInt8((values[(values.count - 1) / 2] + values[values.count / 2]) / 2)
                })
        }
    }
}
