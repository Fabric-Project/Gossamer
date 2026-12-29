import Foundation
import Metal
import simd

/// Measures the detail in photos, and which splats are too coarse or too fine for it.
final class Detail
{
    static let cellCount = 27
    private static let scales = [1, 1.5, 2.25, 3.375]
    private static let maxRadius = 15

    private let gpu: GPU
    private let decode, blurPass, resize, products, maximum, distance, add, finish, update: MTLComputePipelineState

    init(gpu: GPU) throws
    {
        self.gpu = gpu
        func make(_ name: String) throws -> MTLComputePipelineState
        {
            try gpu.pipeline(name, in: "Detail")
        }
        decode = try make("decodePhoto")
        blurPass = try make("blurImage")
        resize = try make("resizeImage")
        products = try make("gradientProducts")
        maximum = try make("maximumTrace")
        distance = try make("imageDistance")
        add = try make("addLevel")
        finish = try make("finishMap")
        update = try make("updateDetail")
    }

    /// `photo` holds RGBA8 pixels. Returns one float per pixel.
    func encodeMap(_ photo: MTLBuffer, width: Int, height: Int) throws -> MTLBuffer
    {
        let size = SIMD2(UInt32(width), UInt32(height))
        let output = try gpu.buffer("detail.map", length: width * height * 4)
        let peak = try gpu.buffer("detail.peak", length: 4)
        try gpu.run("detail map") { commands in
            try commands.clear(peak, length: 4)
            try commands.compute { encoder in
                let source = try image("source", size)
                encoder.set(decode, [0: photo, 1: source.buffer])
                encoder.dispatch(threads: source.pixels)
                let smooth = try blur(encoder, source, sigma: 1, into: "smooth")
                let tensor = try encodeTensor(encoder, smooth, peak: peak)
                let sums = try encodeLevels(encoder, source, smooth, tensor, peak: peak)
                encoder.set(finish, [0: sums.buffer, 1: output])
                encoder.dispatch(threads: sums.pixels)
            }
        }
        return output
    }

    /// How strongly, and in which directions, the brightness changes around every pixel. `peak` gets the largest value.
    private func encodeTensor(_ encoder: MTLComputeCommandEncoder, _ smooth: Image, peak: MTLBuffer) throws -> Image
    {
        let raw = try image("products", smooth.size)
        encoder.set(products, [1: smooth.buffer, 2: raw.buffer])
        encoder.setValue(smooth.size, index: 0)
        encoder.dispatch(threads: raw.pixels)
        let tensor = try blur(encoder, raw, sigma: 1, into: "tensor")
        encoder.set(maximum, [0: tensor.buffer, 1: peak])
        encoder.dispatch(threads: tensor.pixels)
        return tensor
    }

    /// Adds up what every scale tells.
    private func encodeLevels(_ encoder: MTLComputeCommandEncoder, _ source: Image, _ smooth: Image, _ tensor: Image, peak: MTLBuffer)
        throws -> Image
    {
        let sums = try image("sums", source.size)
        var current = smooth
        for (index, scale) in Self.scales.enumerated()
        {
            let band =
                index == 0 ? try difference(encoder, source, smooth, into: "band.0") : try encodeBand(encoder, index, from: &current)
            let level = try shrinkAndBlur(encoder, tensor, sigma: 3 * scale, into: "level.\(index)")
            encoder.set(add, [1: level.buffer, 2: band.buffer, 3: peak, 4: sums.buffer])
            encoder.setValue(
                Level(
                    size: source.size, tensorSize: level.size, bandSize: band.size, inverseScaleSquared: Float(1 / (scale * scale)),
                    isFirst: index == 0 ? 1 : 0), index: 0)
            encoder.dispatch(threads: sums.pixels)
        }
        return sums
    }

    /// What disappears between the previous scale and this one. The coarsest is computed at reduced size.
    private func encodeBand(_ encoder: MTLComputeCommandEncoder, _ index: Int, from current: inout Image) throws -> Image
    {
        let scale = Self.scales[index]
        let sigma = (scale * scale - Self.scales[index - 1] * Self.scales[index - 1]).squareRoot()
        let next =
            index < Self.scales.count - 1
            ? try blur(encoder, current, sigma: sigma, into: "smooth.\(index)")
            : try shrinkAndBlur(encoder, current, sigma: sigma, into: "smooth.\(index)")
        let full = try difference(encoder, current, next, into: "difference")
        current = next
        return try shrinkAndBlur(encoder, full, sigma: 2 * scale, into: "band.\(index)")
    }

    private func image(_ name: String, _ size: SIMD2<UInt32>) throws -> Image
    {
        Image(buffer: try gpu.buffer("detail.\(name)", length: Int(size.x * size.y) * 16), size: size)
    }

    private func blur(_ encoder: MTLComputeCommandEncoder, _ input: Image, sigma: Double, into name: String) throws -> Image
    {
        let limit = Int(min(input.size.x, input.size.y)) - 2 // Mirrored borders must stay inside the image.
        let radius = max(0, min(Int(8 * sigma + 1) / 2, limit, Self.maxRadius))
        var weights = (-radius...radius).map { exp(-Double($0 * $0) / (2 * sigma * sigma)) }
        let sum = weights.reduce(0, +)
        weights = weights.map { $0 / sum }
        let half = try image("half", input.size)
        let output = try image(name, input.size)
        for (vertical, from, to) in [(UInt32(0), input, half), (1, half, output)]
        {
            let header = [input.size.x, input.size.y, UInt32(radius), vertical]
            let words = header + weights.map { Float($0).bitPattern } + [UInt32](repeating: 0, count: 2 * (Self.maxRadius - radius) + 1)
            encoder.set(blurPass, [1: from.buffer, 2: to.buffer])
            encoder.setBytes(words, length: words.count * 4, index: 0)
            encoder.dispatch(threads: output.pixels)
        }
        return output
    }

    /// Blurs at the lowest resolution that still represents the result.
    private func shrinkAndBlur(_ encoder: MTLComputeCommandEncoder, _ input: Image, sigma: Double, into name: String) throws -> Image
    {
        let factor = max(1, min(UInt32(sigma), input.size.x / 4, input.size.y / 4))
        let small = try image("small", input.size / SIMD2(repeating: factor))
        encoder.set(resize, [1: input.buffer, 2: small.buffer])
        encoder.setValue([input.size, small.size], index: 0)
        encoder.dispatch(threads: small.pixels)
        return try blur(encoder, small, sigma: sigma / (Double(input.size.y) / Double(small.size.y)), into: name)
    }

    private func difference(_ encoder: MTLComputeCommandEncoder, _ a: Image, _ b: Image, into name: String) throws -> Image
    {
        let output = try image(name, a.size)
        encoder.set(distance, [1: a.buffer, 2: b.buffer, 3: output.buffer])
        encoder.setValue([b.size, a.size], index: 0)
        encoder.dispatch(threads: output.pixels)
        return output
    }

    /// Call after this view's backward pass, which must have collected statistics.
    func encodeStatistics(
        _ state: TrainingState, pass: Rasterizer.Pass, rasterizer: Rasterizer, map: MTLBuffer,
        imageGradient: MTLBuffer, seed: UInt32
    ) throws
    {
        let projected = try rasterizer.projected(pass)
        let sums = try rasterizer.sums(pass)
        try gpu.run("detail statistics") {
            try $0.compute { encoder in
                encoder.set(
                    update,
                    [
                        2: state.model.geometry, 3: projected, 4: sums, 5: map, 6: imageGradient, 7: state.detail, 8: state.probes,
                        9: state.model.motion
                    ])
                encoder.setValue(pass.uniforms, index: 0)
                encoder.setValue(SIMD2(UInt32(pass.slot) * pass.uniforms.splatCount, seed), index: 1)
                encoder.dispatch(threads: state.model.count)
            }
        }
    }
}
