import Accelerate
import simd

/// Where whoever moves is, from their silhouettes in all cameras: the space that every camera sees them in front of.
struct VisualHull {
    /// The longer side of silhouettes. Everything below is in their pixels.
    static let longestSide = 960

    /// Who moves in one picture, and the picture itself.
    struct Silhouette: Sendable {
        var width, height: Int
        /// 1 for whoever moves
        var mask: [UInt8]
        /// 1 only well within them, where the picture surely shows them and nothing behind
        var core: [UInt8] = []
        var colors: [SIMD4<UInt8>]

        /// `people` as `People` finds them, slightly grown. Without them, where a picture differs from the empty room, without specks and holes.
        init(_ picture: PixelImage, room: PixelImage, people: [UInt8]? = nil) {
            (width, height, mask) = (picture.width, picture.height, [])
            let (w, h) = (width, height), count = w * h
            precondition(room.width == w && room.height == h)
            colors = picture.pixels.array(of: SIMD4<UInt8>.self, count: count)
            if let people {
                mask = people
                core = spread(5, false)
                mask = spread(5, true)
                return
            }
            let empty = room.pixels.contents().assumingMemoryBound(to: SIMD4<UInt8>.self)
            var difference = [SIMD4<Int16>](repeating: .zero, count: count), across = difference
            for i in 0..<count { difference[i] = SIMD4<Int16>(truncatingIfNeeded: colors[i]) &- SIMD4<Int16>(truncatingIfNeeded: empty[i]) }
            mask = [UInt8](repeating: 0, count: count)
            // Weights 1 4 6 4 1 in both directions add up to 256. Beyond a side comes the outermost pixel again.
            func blurred(_ p: UnsafePointer<SIMD4<Int16>>, _ a: Int, _ b: Int, _ c: Int, _ d: Int, _ e: Int) -> SIMD4<Int32> {
                func wide(_ i: Int) -> SIMD4<Int32> { SIMD4<Int32>(truncatingIfNeeded: p[i]) }
                return (wide(a) &+ wide(e)) &+ (wide(b) &+ wide(d)) &* 4 &+ wide(c) &* 6
            }
            difference.withUnsafeBufferPointer { source in across.withUnsafeMutableBufferPointer { target in
                for y in 0..<h { for x in 0..<w {
                    let row = y * w
                    target[row + x] = SIMD4<Int16>(truncatingIfNeeded: blurred(source.baseAddress!, row + max(x - 2, 0), row + max(x - 1, 0), row + x, row + min(x + 1, w - 1), row + min(x + 2, w - 1)))
                } }
            } }
            across.withUnsafeBufferPointer { source in mask.withUnsafeMutableBufferPointer { target in
                for y in 0..<h { for x in 0..<w {
                    let v = blurred(source.baseAddress!, max(y - 2, 0) * w + x, max(y - 1, 0) * w + x, y * w + x, min(y + 1, h - 1) * w + x, min(y + 2, h - 1) * w + x)
                    if max(abs(v.x), abs(v.y), abs(v.z)) > 18 * 256 { target[y * w + x] = 1 }
                } }
            } }
            for (size, grows) in [(3, false), (3, true), (15, true), (15, false)] { mask = spread(size, grows) }
            core = spread(5, false)
            mask = spread(5, true)
        }

        /// The mask's value at a place from 0 to 1 across and down
        subscript(at: SIMD2<Float>) -> UInt8 { mask[index(at)] }
        subscript(core at: SIMD2<Float>) -> UInt8 { core[index(at)] }
        private func index(_ at: SIMD2<Float>) -> Int { min(max(Int(at.y * Float(height)), 0), height - 1) * width + min(max(Int(at.x * Float(width)), 0), width - 1) }

        /// The mask's largest or smallest value within a square of `size` pixels.
        private func spread(_ size: Int, _ grows: Bool) -> [UInt8] {
            var mask = mask, result = [UInt8](repeating: 0, count: mask.count)
            mask.withUnsafeMutableBytes { from in result.withUnsafeMutableBytes { to in
                var a = vImage_Buffer(data: from.baseAddress!, height: vImagePixelCount(height), width: vImagePixelCount(width), rowBytes: width), b = a
                b.data = to.baseAddress!
                let step = grows ? vImageMax_Planar8 : vImageMin_Planar8, error = step(&a, &b, nil, 0, 0, vImagePixelCount(size), vImagePixelCount(size), 0)
                precondition(error == kvImageNoError)
            } }
            return result
        }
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

    /// At most `limit` points on the surface of whoever moves, with their colors.
    func surface(_ views: [Silhouette], limit: Int, seed: UInt64) -> [(position: SIMD3<Float>, color: SIMD3<UInt8>)] {
        let n = cells
        // All of the room first, then closely what is found there
        guard let (first, last) = Self.bounds(inside(views, low, (high - low) / Float(n - 1)), n) else { return [] }
        let coarse = (high - low) / Float(n - 1), origin = low + (first - 2) * coarse, step = (last - first + 4) * coarse / Float(n - 1)
        let solid = inside(views, origin, step)
        var shell = solid.indices.filter { i in
            guard solid[i] else { return false }
            let (x, y, z) = (i / (n * n), i / n % n, i % n)
            return x == 0 || y == 0 || z == 0 || x == n - 1 || y == n - 1 || z == n - 1 || !solid[i - 1] || !solid[i + 1]
                || !solid[i - n] || !solid[i + n] || !solid[i - n * n] || !solid[i + n * n]
        }
        if shell.count > limit {
            var random = SeededRandom(state: seed)
            shell.shuffle(using: &random)
            shell.removeLast(shell.count - limit)
        }
        let points = shell.map { i in origin + SIMD3(Float(i / (n * n)), Float(i / n % n), Float(i % n)) * step }
        return zip(points, colors(points, views)).map { ($0, $1) }
    }

    /// The first and last cells along each axis that are inside.
    private static func bounds(_ solid: [Bool], _ n: Int) -> (SIMD3<Float>, SIMD3<Float>)? {
        var first = SIMD3<Int>(repeating: n), last = SIMD3<Int>(repeating: -1)
        for (i, isInside) in solid.enumerated() where isInside {
            let cell = SIMD3(i / (n * n), i / n % n, i % n)
            first = pointwiseMin(first, cell)
            last = pointwiseMax(last, cell)
        }
        return last.x < 0 ? nil : (SIMD3<Float>(first), SIMD3<Float>(last))
    }

    /// Whether at least 9 in 10 of the cameras that see a cell see somebody there. Three cameras must see it, or a third of many.
    private func inside(_ views: [Silhouette], _ origin: SIMD3<Float>, _ step: SIMD3<Float>) -> [Bool] {
        let n = cells, needed = max(3, Int((0.36 * Float(cameras.count)).rounded()))
        var seen = [UInt8](repeating: 0, count: n * n * n), hits = seen
        for (camera, view) in zip(cameras, views) {
            let r = camera.rotation, across = SIMD3(r.0.z, r.1.z, r.2.z) * step.z, (w, h) = (Float(view.width), Float(view.height))
            view.mask.withUnsafeBufferPointer { mask in seen.withUnsafeMutableBufferPointer { seen in hits.withUnsafeMutableBufferPointer { hits in
                for x in 0..<n { for y in 0..<n {
                    let p = origin + SIMD3(Float(x), Float(y), 0) * step, row = (x * n + y) * n
                    let q = SIMD3(simd_dot(r.0, p), simd_dot(r.1, p), simd_dot(r.2, p)) + camera.translation
                    for z in 0..<n {
                        let at = q + Float(z) * across
                        guard at.z > 0.1 else { continue }
                        let u = camera.focal.x * at.x / at.z + camera.center.x, v = camera.focal.y * at.y / at.z + camera.center.y
                        guard u >= 0, v >= 0, u < w, v < h else { continue }
                        seen[row + z] &+= 1
                        hits[row + z] &+= mask[Int(v) * view.width + Int(u)]
                    }
                } }
            } } }
        }
        return zip(seen, hits).map { Int($0) >= needed && 10 * Int($1) >= 9 * Int($0) }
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
