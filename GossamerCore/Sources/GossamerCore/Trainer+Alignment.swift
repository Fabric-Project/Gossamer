import Foundation
import Metal
import simd

/// Scores cameras that took no part in training fairly: where they were found may not fit cameras that have been adjusted since, and each camera has colors of
/// its own.
extension Trainer
{
    /// What one camera saw, and from where as far as known
    public typealias Sight = (image: PixelImage, camera: Camera)

    /// Moves and turns a camera until its pictures fit the splat best, which stays as it is. All pictures are moved alike. Returns where they were taken.
    public func align(_ sights: [Sight], steps: Int = 300) throws -> [Camera]
    {
        let small = try processor.shrink(sights.map(\.image), by: 2)
        let cameras = zip(sights, small).map { $0.camera.resized(width: $1.width, height: $1.height) }
        var poses = CameraPoses(cameras.map { (0, $0) }, distance: radius, staysCentered: false)
        var random = SeededRandom(state: 0)
        for step in 0..<steps
        {
            try autoreleasepool {
                let i = Int.random(in: sights.indices, using: &random)
                let camera = poses.shifts[0].applied(to: cameras[i])
                let slope = try slope(small[i], camera, pivot: poses.pivot(0))
                poses.update([(0, slope)], rate: 0.5 * pow(0.02, Double(step) / Double(steps)))
            }
        }
        return sights.map { poses.shifts[0].applied(to: $0.camera) }
    }

    /// The same for a single photo
    public func align(_ photo: Photo, _ camera: Camera, steps: Int = 300) throws -> Camera
    {
        try align([(image: processor.upload(photo), camera: camera)], steps: steps)[0]
    }

    private func slope(_ photo: PixelImage, _ camera: Camera, pivot: SIMD3<Double>) throws -> CameraPoses.Slope
    {
        let degree = Int(options.degree)
        var passes = [
            try rasterizer.encodeProjection(state.model, camera: camera, degree: degree, settings: options.renderSettings, slot: 0, slots: 1)
        ]
        try gpu.commit(wait: true)
        let image = try rasterizer.encodeRender(&passes)[0]
        try gpu.commit(wait: true)
        let count = camera.width * camera.height
        let seen = image.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let truth = photo.pixels.contents().assumingMemoryBound(to: SIMD4<UInt8>.self)
        let fit = ColorFit(count) { (SIMD4<Float>(truth[$0]) / 255, seen[$0]) }
        let target = try gpu.buffer("aligned.target", length: count * 4)
        nonisolated(unsafe) let bytes = target.contents().assumingMemoryBound(to: SIMD4<UInt8>.self)
        nonisolated(unsafe) let source = truth
        concurrentChunks(count) {
            for p in $0
            {
                let color = simd_clamp(fit.apply(SIMD4<Float>(source[p]) / 255), .zero, .one) * 255
                bytes[p] = SIMD4<UInt8>(color.rounded(.toNearestOrEven))
                bytes[p].w = source[p].w
            }
        }
        let gradient = try loss.encodeGradient(image: image, target: target, width: camera.width, height: camera.height, weights: options.loss)
        _ = try rasterizer.encodeBackward(passes, imageGradients: [gradient])
        try poseSlopes.encode(state.model, passes: passes, rasterizer: rasterizer, pivots: [pivot])
        try gpu.commit(wait: true)
        return try poseSlopes.read(1)[0]
    }
}

/// The factor and offset per color that bring one picture closest to another
struct ColorFit
{
    private var factor = SIMD4<Float>.one, offset = SIMD4<Float>.zero

    init(_ count: Int, _ pair: (Int) -> (from: SIMD4<Float>, to: SIMD4<Float>))
    {
        var (x, y, xx, xy) = (SIMD4<Double>.zero, SIMD4<Double>.zero, SIMD4<Double>.zero, SIMD4<Double>.zero)
        let step = max(1, count / 100_000)
        let used = Double((count + step - 1) / step)
        for i in stride(from: 0, to: count, by: step)
        {
            let (from, to) = pair(i)
            let (a, b) = (SIMD4<Double>(from), SIMD4<Double>(to))
            x += a
            y += b
            xx += a * a
            xy += a * b
        }
        let spread = xx / used - x / used * (x / used)
        let slope = (xy / used - x / used * (y / used)) / simd_max(spread, SIMD4(repeating: 1e-6))
        factor = SIMD4<Float>(simd_clamp(slope, SIMD4(repeating: 0.2), SIMD4(repeating: 5)))
        offset = SIMD4<Float>(y / used) - factor * SIMD4<Float>(x / used)
    }

    func apply(_ color: SIMD4<Float>) -> SIMD4<Float>
    {
        factor * color + offset
    }
}

extension Photo
{
    /// With the colors that come closest to another picture of the same
    public func matchingColors(of other: Photo) -> Photo
    {
        func color(_ photo: Photo, _ i: Int) -> SIMD4<Float>
        {
            SIMD4(Float(photo.rgba[i * 4]), Float(photo.rgba[i * 4 + 1]), Float(photo.rgba[i * 4 + 2]), 255) / 255
        }
        let fit = ColorFit(width * height) { (color(self, $0), color(other, $0)) }
        var bytes = rgba
        for i in 0..<width * height
        {
            let new = simd_clamp(fit.apply(color(self, i)), .zero, .one) * 255
            for c in 0..<3
            {
                bytes[i * 4 + c] = UInt8(new[c].rounded(.toNearestOrEven))
            }
        }
        return Photo(width: width, height: height, rgba: bytes)
    }
}
