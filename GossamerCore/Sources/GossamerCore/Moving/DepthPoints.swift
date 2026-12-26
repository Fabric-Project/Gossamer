import simd

/// Points on everything that one picture shows, from guessed depth that is fitted to points whose place is known. Few cameras leave
/// much of a room seen by only one of them, where matching finds nothing.
struct DepthPoints {
    /// Pixels between points, of a picture 1920 wide. Closer together than `cell`, only one stays.
    private static let step: Float = 8, cell: Float = 0.04

    private let camera: Camera, nearness: [Float]
    /// 1 / depth = scale * nearness + shift
    private let scale, shift: Float
    /// Things so far away that nothing says how far
    private let far: Float

    /// `nearness` is what `FlashDepth` says about the picture of `camera`. Nil if too few of the `known` points help.
    init?(_ camera: Camera, nearness: [Float], known: [SIMD3<Float>]) {
        (self.camera, self.nearness) = (camera, nearness)
        var pairs: [(x: Double, y: Double)] = [], depths: [Float] = []
        for p in known {
            let depth = simd_dot(camera.rotation.2, p) + camera.translation.z
            guard depth > 0.3, let at = camera.project(p), at.x >= 0, at.y >= 0, at.x < Float(camera.width), at.y < Float(camera.height) else { continue }
            pairs.append((Double(Self.sample(nearness, camera, at)), Double(1 / depth)))
            depths.append(depth)
        }
        guard pairs.count >= 20 else { return nil }
        // Least squares of relative errors, that trusts pairs less the more they are off. Some of the points are hidden here.
        var weights = pairs.map { 1 / $0.y }, line = (scale: 0.0, shift: 0.0)
        for _ in 0..<30 {
            var (xx, x, one, xy, y) = (0.0, 0.0, 0.0, 0.0, 0.0)
            for (p, w) in zip(pairs, weights) { let v = w * w; xx += v * p.x * p.x; x += v * p.x; one += v; xy += v * p.x * p.y; y += v * p.y }
            let determinant = xx * one - x * x
            guard determinant > 1e-12 * xx * one else { return nil }
            line = ((xy * one - x * y) / determinant, (xx * y - x * xy) / determinant)
            weights = pairs.map { p in 1 / p.y / max(abs(line.scale * p.x + line.shift - p.y) / p.y, 0.02).squareRoot() }
        }
        guard line.scale > 0 else { return nil }
        (scale, shift) = (Float(line.scale), Float(line.shift))
        far = depths.sorted()[min(depths.count * 99 / 100, depths.count - 1)] * 1.3
    }

    private static func sample(_ values: [Float], _ camera: Camera, _ at: SIMD2<Float>) -> Float {
        let (w, h) = (camera.width, camera.height), x = min(max(at.x - 0.5, 0), Float(w) - 1.001), y = min(max(at.y - 0.5, 0), Float(h) - 1.001)
        let (i, j) = (Int(x), Int(y)), (a, b) = (x - Float(i), y - Float(j)), k = j * w + i
        return (values[k] * (1 - a) + values[k + 1] * a) * (1 - b) + (values[k + w] * (1 - a) + values[k + w + 1] * a) * b
    }

    /// `picture` is what the camera saw, at its size. `isHidden` says where that isn't the room, from 0 to 1 across and down.
    func points(_ picture: PixelImage, isHidden: (SIMD2<Float>) -> Bool = { _ in false }) -> [ColmapScene.Point] {
        let step = Self.step * Float(max(camera.width, camera.height)) / 1920, colors = picture.pixels.array(of: SIMD4<UInt8>.self, count: picture.width * picture.height)
        var result: [ColmapScene.Point] = []
        for y in stride(from: step / 2, to: Float(camera.height), by: step) {
            for x in stride(from: step / 2, to: Float(camera.width), by: step) {
                let inverse = scale * Self.sample(nearness, camera, [x, y]) + shift
                guard inverse > 1 / far, !isHidden([x / Float(camera.width), y / Float(camera.height)]) else { continue }
                let ray = SIMD3((SIMD2(x, y) - camera.center) / camera.focal, 1) / inverse - camera.translation, r = camera.rotation, c = colors[Int(y) * camera.width + Int(x)]
                result.append(.init(position: r.0 * ray.x + r.1 * ray.y + r.2 * ray.z, color: SIMD3(c.x, c.y, c.z)))
            }
        }
        return result
    }

    static func thinned(_ points: [ColmapScene.Point]) -> [ColmapScene.Point] {
        var taken = Set<SIMD3<Int32>>()
        return points.filter { taken.insert(SIMD3<Int32>(($0.position / cell).rounded(.down))).inserted }
    }
}
