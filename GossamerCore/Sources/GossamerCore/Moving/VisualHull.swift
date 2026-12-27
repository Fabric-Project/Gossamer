import simd

/// Where whoever moves is, from their silhouettes in all cameras: the space that every camera sees them in front of.
struct VisualHull: Sendable {
    /// The longer side of silhouettes. Everything below is in their pixels.
    static let longestSide = 960

    /// Who moves in one picture, and the picture itself. `MovingGPU` makes them.
    struct Silhouette: Sendable {
        var width, height: Int
        /// 1 for whoever moves, slightly grown
        var mask: Shared<UInt8>
        /// 1 only well within them, where the picture surely shows them and nothing behind
        var core: Shared<UInt8>
        var colors: Shared<SIMD4<UInt8>>

        /// The mask's value at a place from 0 to 1 across and down
        subscript(at: SIMD2<Float>) -> UInt8 { mask[index(at)] }
        subscript(core at: SIMD2<Float>) -> UInt8 { core[index(at)] }
        private func index(_ at: SIMD2<Float>) -> Int { min(max(Int(at.y * Float(height)), 0), height - 1) * width + min(max(Int(at.x * Float(width)), 0), width - 1) }
    }

    /// For silhouettes, without distortion.
    let cameras: [Camera]
    /// Where to look.
    let low, high: SIMD3<Float>
    /// Cells along each side
    var cells = 160

    init(_ cameras: [Camera], around points: [SIMD3<Float>]) {
        self.cameras = cameras
        var (low, high) = (cameras[0].position, cameras[0].position)
        for c in cameras { (low, high) = (simd_min(low, c.position), simd_max(high, c.position)) }
        for axis in 0..<3 where !points.isEmpty { // A few points may be far off
            let values = points.map { $0[axis] }.sorted()
            low[axis] = min(low[axis], values[values.count / 50])
            high[axis] = max(high[axis], values[values.count - 1 - values.count / 50])
        }
        (self.low, self.high) = (low, high)
    }

    /// At most `limit` points per moment on the surface of whoever moves, with their colors.
    func surfaces(_ moments: [[Silhouette]], limit: Int, _ gpu: MovingGPU) throws -> [[(position: SIMD3<Float>, color: SIMD3<UInt8>)]] {
        // Three cameras must see a cell, or a third of many.
        let n = cells, needed = max(3, Int((0.36 * Float(cameras.count)).rounded()))
        let points = try moments.enumerated().map { seed, views -> [SIMD3<Float>] in
            guard var (shell, origin, step) = try gpu.surface(cameras, views.map(\.mask), low: low, high: high, cells: n, needed: needed) else { return [] }
            if shell.count > limit {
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
    private func colors(_ points: [SIMD3<Float>], _ views: [Silhouette]) -> [SIMD3<UInt8>] {
        let side = 4 // Pixels among which the nearest point hides the others
        var sure = [[SIMD4<UInt8>]](repeating: [], count: points.count), hidden = sure, edge = sure
        for (camera, view) in zip(cameras, views) {
            let columns = view.width / side + 1
            var near = [Float](repeating: .infinity, count: columns * (view.height / side + 1))
            let places = points.map { p -> (pixel: Int, cell: Int, depth: Float)? in
                let depth = simd_dot(camera.rotation.2, p) + camera.translation.z
                guard let at = camera.project(p), at.x >= 0, at.y >= 0, at.x < Float(view.width), at.y < Float(view.height) else { return nil }
                let (u, v) = (Int(at.x), Int(at.y)), cell = v / side * columns + u / side
                near[cell] = min(near[cell], depth)
                return (v * view.width + u, cell, depth)
            }
            for (i, place) in places.enumerated() {
                guard let place else { continue }
                let color = view.colors[place.pixel], isInFront = place.depth < near[place.cell] + 0.1
                if view.core[place.pixel] == 0 { edge[i].append(color) } else if isInFront { sure[i].append(color) } else { hidden[i].append(color) }
            }
        }
        return points.indices.map { i in
            let colors = !sure[i].isEmpty ? sure[i] : !hidden[i].isEmpty ? hidden[i] : edge[i]
            guard !colors.isEmpty else { return SIMD3(repeating: 128) }
            return SIMD3((0..<3).map { c in
                let values = colors.map { Int($0[c]) }.sorted()
                return UInt8((values[(values.count - 1) / 2] + values[values.count / 2]) / 2)
            })
        }
    }
}
