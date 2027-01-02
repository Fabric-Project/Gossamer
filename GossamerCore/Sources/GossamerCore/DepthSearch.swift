import Foundation
import Metal
import simd

/// Finds points where photos show something but matching found little: along the ray of every few pixels, the depth at which nearby photos show the same.
/// After the idea of RapidGS, which starts all its splats so.
final class DepthSearch
{
    struct Settings
    {
        /// Pixels between rays, at the size that photos are compared at
        var step = 6
        var longestSide = 1000
        /// How alike photos must be at the depth found, from -1 to 1, and by how much less at any other
        var likeness: Float = 0.8, clearance: Float = 0.05
        /// How many neighbors must have found the same depth, give or take a share of it
        var votes = 2, tolerance: Float = 0.02
        /// Points are at least so far apart and away from matched ones, as a share of their distance from the cameras
        var cell: Float = 0.02
        var limit = 100_000
    }

    private struct Level
    {
        var size: SIMD2<UInt32>, scale: Float
    }

    private struct Sweep
    {
        var turns: (simd_float3x3, simd_float3x3, simd_float3x3, simd_float3x3)
        var shifts: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
        var neighbors, step: UInt32, nearest, farthest: Float
        var coarse, fine: Level
    }

    private struct View
    {
        let camera: Camera, coarse, fine: PixelImage
        /// What one over the depth may be
        var range: ClosedRange<Float> = 0...1
        var neighbors: [Int] = []
        var columns = 0, rows = 0, step: Float = 1
        /// Depth, likeness, clearance and contrast, per ray
        var found: [SIMD4<Float>] = []
    }

    private struct Found
    {
        let point: ColmapScene.Point, worth: Float
    }

    private let gpu: GPU, processor: ImageProcessor, settings: Settings
    private let sweep: MTLComputePipelineState
    private(set) var log = ""

    init(gpu: GPU, processor: ImageProcessor, settings: Settings = Settings()) throws
    {
        self.gpu = gpu
        self.processor = processor
        self.settings = settings
        sweep = try gpu.pipeline("sweepDepth", in: "DepthSearch")
    }

    /// Points besides `matched`, which tell how far away things are at all. None for photos that aren't in memory
    func points(_ photos: [TrainingPhoto], matched: [ColmapScene.Point]) throws -> [ColmapScene.Point]
    {
        let usable = photos.filter { $0.image != nil }
        guard usable.count >= 3, matched.count >= 100 else
        {
            return []
        }
        var views = try usable.map { try view($0) }
        arrange(&views, by: matched.map(\.position))
        for i in views.indices where !views[i].neighbors.isEmpty
        {
            try search(&views[i], among: views)
        }
        let (found, settings) = (views, settings)
        let parts = try concurrentMap(found.count) { Self.agreed(found, $0, settings) }
        let points = thinned(parts.flatMap { $0 }, besides: matched, cameras: found.map(\.camera))
        log = "\(parts.reduce(0) { $0 + $1.count }) depths on which photos agree, \(points.count) points where matching found none"
        return points
    }

    private func view(_ photo: TrainingPhoto) throws -> View
    {
        let image = photo.image!
        let scale = max(1, Int((Float(max(image.width, image.height)) / Float(settings.longestSide)).rounded()))
        let fine = try scale == 1 ? image : processor.shrink([image], by: scale)[0]
        return View(camera: photo.camera, coarse: try processor.shrink([image], by: 2 * scale)[0], fine: fine, step: Float(settings.step * scale))
    }

    // MARK: Neighbors

    /// Chooses the 4 photos that see the most of the same points from somewhat elsewhere, and how near and far to look.
    private func arrange(_ views: inout [View], by points: [SIMD3<Float>])
    {
        let some = stride(from: 0, to: points.count, by: max(1, points.count / 3000)).map { points[$0] }
        let cameras = views.map(\.camera)
        let depths = cameras.map { camera in some.map { Self.depth($0, camera) } }
        // Nothing in here throws.
        let chosen = try! concurrentMap(views.count) { i -> (ClosedRange<Float>, [Int])? in
            let seen = some.indices.filter { depths[i][$0] != nil }
            guard seen.count >= 20 else
            {
                return nil
            }
            let sorted = seen.map { depths[i][$0]! }.sorted()
            let range = 0.4 / sorted[sorted.count * 98 / 100]...1.6 / sorted[sorted.count / 50]
            let scores = cameras.indices.map { j -> Float in
                j == i
                    ? 0
                    : seen.reduce(Float(0)) { sum, k in
                        guard depths[j][k] != nil else
                        {
                            return sum
                        }
                        let a = simd_normalize(cameras[i].position - some[k])
                        let b = simd_normalize(cameras[j].position - some[k])
                        let angle = acos(min(simd_dot(a, b), 1)) * 180 / .pi
                        // Photos from the same spot agree on any depth.
                        guard angle > 1 else
                        {
                            return sum
                        }
                        let off = angle < 8 ? (angle - 8) / 4 : (angle - 8) / 14
                        return sum + exp(-off * off / 2)
                    }
            }
            return (range, scores.indices.filter { scores[$0] > 2 }.sorted { scores[$0] > scores[$1] }.prefix(4).map { $0 })
        }
        for (i, one) in chosen.enumerated()
        {
            if let one
            {
                (views[i].range, views[i].neighbors) = one
            }
        }
    }

    /// Nil if the camera doesn't see it
    private static func depth(_ p: SIMD3<Float>, _ camera: Camera) -> Float?
    {
        let z = simd_dot(camera.rotation.2, p) + camera.translation.z
        guard z > 0.01, let at = camera.project(p), at.x >= 0, at.y >= 0, at.x < Float(camera.width), at.y < Float(camera.height) else
        {
            return nil
        }
        return z
    }

    // MARK: Search

    private static func projection(_ c: Camera) -> simd_float3x3
    {
        simd_float3x3(rows: [[c.focal.x, 0, c.center.x], [0, c.focal.y, c.center.y], [0, 0, 1]])
    }

    private static func rotation(_ c: Camera) -> simd_float3x3
    {
        simd_float3x3(rows: [c.rotation.0, c.rotation.1, c.rotation.2])
    }

    private static func level(_ image: PixelImage, _ camera: Camera) -> Level
    {
        Level(size: [UInt32(image.width), UInt32(image.height)], scale: Float(camera.width) / Float(image.width))
    }

    private func search(_ view: inout View, among views: [View]) throws
    {
        let own = view.camera
        let others = view.neighbors.map { views[$0] }
        let back = Self.rotation(own).transpose * Self.projection(own).inverse
        var turns = [simd_float3x3](repeating: simd_float3x3(), count: 4)
        var shifts = [SIMD4<Float>](repeating: .zero, count: 4)
        for (k, other) in others.enumerated()
        {
            let forth = Self.projection(other.camera) * Self.rotation(other.camera)
            turns[k] = forth * back
            shifts[k] = SIMD4(
                Self.projection(other.camera) * other.camera.translation - forth * (Self.rotation(own).transpose * own.translation), 0)
        }
        var u = Sweep(
            turns: (turns[0], turns[1], turns[2], turns[3]), shifts: (shifts[0], shifts[1], shifts[2], shifts[3]), neighbors: UInt32(others.count),
            step: UInt32(view.step), nearest: view.range.upperBound, farthest: view.range.lowerBound, coarse: Self.level(view.coarse, own),
            fine: Self.level(view.fine, own))
        view.columns = own.width / Int(view.step)
        view.rows = own.height / Int(view.step)
        let count = view.columns * view.rows
        let result = try gpu.buffer("sweep.result", length: count * 16)
        // Those that are missing are never read.
        let all = (0..<4).map { $0 < others.count ? others[$0] : others[0] }
        let levels = all.flatMap { [Self.level($0.coarse, $0.camera), Self.level($0.fine, $0.camera)] }
        let (columns, rows) = (view.columns, view.rows)
        let (coarse, fine) = (view.coarse, view.fine)
        try gpu.run("search depth") { commands in
            try commands.compute { encoder in
                var buffers: [Int: MTLBuffer] = [1: result, 2: coarse.pixels, 3: fine.pixels]
                for (k, other) in all.enumerated()
                {
                    buffers[4 + k] = other.coarse.pixels
                    buffers[8 + k] = other.fine.pixels
                }
                encoder.set(sweep, buffers)
                encoder.setBytes(&u, length: MemoryLayout<Sweep>.stride, index: 0)
                encoder.setBytes(levels, length: MemoryLayout<Level>.stride * levels.count, index: 12)
                encoder.dispatchThreads(
                    MTLSize(width: columns, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 4, depth: 1))
            }
        }
        view.found = result.array(of: SIMD4<Float>.self, count: count)
    }

    // MARK: Agreement

    private static func isClear(_ found: SIMD4<Float>, _ settings: Settings) -> Bool
    {
        found.x > 0 && found.y > settings.likeness && found.z > settings.clearance
    }

    /// What one photo shows at depths that enough of its neighbors found as well
    private static func agreed(_ views: [View], _ i: Int, _ settings: Settings) -> [Found]
    {
        let view = views[i]
        let camera = view.camera
        let back = Self.rotation(camera).transpose
        let colors = view.coarse.pixels.contents().assumingMemoryBound(to: SIMD4<UInt8>.self)
        let scale = Float(camera.width) / Float(view.coarse.width)
        var result: [Found] = []
        for (k, found) in view.found.enumerated() where isClear(found, settings)
        {
            let at = (SIMD2(Float(k % view.columns), Float(k / view.columns)) + 0.5) * view.step
            let p = back * (SIMD3((at - camera.center) / camera.focal, 1) * found.x - camera.translation)
            let votes = view.neighbors.count { confirms(views[$0], p, settings.tolerance) }
            guard votes >= min(settings.votes, view.neighbors.count) else
            {
                continue
            }
            let c = colors[min(Int(at.y / scale), view.coarse.height - 1) * view.coarse.width + min(Int(at.x / scale), view.coarse.width - 1)]
            result.append(Found(point: .init(position: p, color: SIMD3(c.x, c.y, c.z)), worth: Float(votes) + found.y))
        }
        return result
    }

    /// Whether one of the 4 rays nearest to a point found it at the same depth
    private static func confirms(_ view: View, _ p: SIMD3<Float>, _ tolerance: Float) -> Bool
    {
        guard !view.found.isEmpty, let z = Self.depth(p, view.camera), let at = view.camera.project(p) else
        {
            return false
        }
        let place = at / view.step - 0.5
        let (x, y) = (Int(place.x.rounded(.down)), Int(place.y.rounded(.down)))
        for (column, row) in [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)]
            where column >= 0 && row >= 0 && column < view.columns && row < view.rows
        {
            let found = view.found[row * view.columns + column].x
            if found > 0, abs(found - z) < tolerance * z
            {
                return true
            }
        }
        return false
    }

    // MARK: Thinning

    /// Leaves one point per cell, the best, and none near matched ones. Cells grow with the distance from the cameras, as what a pixel shows does.
    private func thinned(
        _ found: [Found], besides matched: [ColmapScene.Point], cameras: [Camera]
    ) -> [ColmapScene.Point]
    {
        let middle = cameras.reduce(SIMD3<Float>.zero) { $0 + $1.position } / Float(cameras.count)
        let radius = ColmapScene.radius(of: cameras)
        func cell(_ p: SIMD3<Float>) -> SIMD4<Int32>
        {
            let level = log2(max(simd_distance(p, middle), radius * 0.3)).rounded(.down)
            return SIMD4(SIMD3<Int32>((p / (exp2(level) * settings.cell)).rounded(.down)), Int32(level))
        }
        var taken = Set<SIMD4<Int32>>()
        for point in matched
        {
            let own = cell(point.position)
            for k in 0..<27
            {
                taken.insert(own &+ SIMD4(Int32(k % 3) - 1, Int32(k / 3 % 3) - 1, Int32(k / 9) - 1, 0))
            }
        }
        let best = found.sorted { $0.worth > $1.worth }.filter { taken.insert(cell($0.point.position)).inserted }
        return best.prefix(settings.limit).map(\.point)
    }
}
