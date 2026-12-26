import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

/// FlashDepth-S (Chou et al., 2025), which says how near everything in a picture is. Ported from MPS-FlashDepth.
///
/// An image encoder (DINOv2 ViT-S), a decoder that joins four of its layers from coarse to fine (DPT), and a small network over time (Mamba 2)
/// in between. Every picture here is the first of its movie, so nothing is carried over.
final class FlashDepth: CameraNetwork {
    static let patch = 14, dim = 384, heads = 6, depth = 12, taps = [2, 5, 8, 11], grid = 37
    /// The longer side of what it sees, in patches.
    private static let longest = 66
    private static let channels = [48, 96, 192, 384], width = 64

    init(device: MTLDevice, weights url: URL) throws { try super.init(device: device, weights: url, precision: .full) }

    /// The size at which it sees pictures of this shape.
    static func inputSize(width w: Int, height h: Int) -> (width: Int, height: Int) {
        let scale = Double(longest) / Double(max(w, h))
        return (max(1, Int((Double(w) * scale).rounded())) * patch, max(1, Int((Double(h) * scale).rounded())) * patch)
    }

    /// About 1 / distance per pixel, up to an unknown factor and offset. 0 is as far as it can tell. The picture must have an `inputSize`.
    func predict(_ image: PixelImage) throws -> [Float] {
        let (rows, columns) = (image.height / Self.patch, image.width / Self.patch), tokens = 1 + rows * columns, shape = [1, tokens, Self.dim]
        try weights.waitUntilLoaded()
        let hidden = try makeBuffer(tokens * Self.dim * 4), kept = try Self.taps.map { _ in try makeBuffer(tokens * Self.dim * 4) }, places = try upload(places(rows, columns))
        try run { commands in
            let embed = try program("embed \(rows) \(columns)") { b in
                let g = b.graph, x = b.patches(b.input("pixels", [1, image.height, image.width, 4], .uInt8), "pretrained.patch_embed.proj", dim: Self.dim, patch: Self.patch)
                let all = g.concatTensors([b.weight("pretrained.cls_token", [1, 1, Self.dim]), x], dimension: 1, name: nil)
                return ["y": g.addition(all, b.input("places", shape, .float32), name: nil)]
            }
            try embed.encode(commands, inputs: ["pixels": (image.pixels, 0), "places": (places, 0)], weights: { $0 }, outputs: ["y": (hidden, 0)])
        }
        for layer in 0..<Self.depth {
            let from = Self.taps.firstIndex(of: layer - 1).map { kept[$0] } ?? hidden, to = Self.taps.firstIndex(of: layer).map { kept[$0] } ?? hidden
            try run {
                try localBlock(shape, epsilon: 1e-6, heads: Self.heads).encode($0, inputs: ["x": (from, 0)], weights: { "pretrained.blocks.\(layer)." + $0 }, outputs: ["y": (to, 0)])
            }
        }
        let output = try makeBuffer(image.width * image.height * 4)
        try run { commands in
            let decode = try program("decode \(rows) \(columns)") { b in ["y": self.decode(b, (0..<4).map { b.input("tap\($0)", shape, .float32) }, rows, columns)] }
            try decode.encode(commands, inputs: Dictionary(uniqueKeysWithValues: kept.enumerated().map { ("tap\($0)", ($1, 0)) }), weights: { $0 }, outputs: ["y": (output, 0)])
        }
        try wait()
        return output.array(of: Float.self, count: image.width * image.height)
    }

    /// What tells the encoder where each patch is: learned for a square of `grid` patches, and resized as DINOv2 does (bicubic).
    private func places(_ rows: Int, _ columns: Int) throws -> [Float] {
        let n = Self.grid, dim = Self.dim, all = try weights.floats("pretrained.pos_embed", shape: [1, 1 + n * n, dim])
        guard rows != n || columns != n else { return all }
        func samples(_ count: Int) -> [[(Int, Float)]] {
            let scale = (Float(count) + 0.1) / Float(n), a: Float = -0.75
            return (0..<count).map { k in
                let at = (Float(k) + 0.5) / scale - 0.5, base = at.rounded(.down)
                return (-1...2).map { step in
                    let x = abs(at - base - Float(step))
                    let weight = x <= 1 ? ((a + 2) * x - (a + 3)) * x * x + 1 : x < 2 ? a * (((x - 5) * x + 8) * x - 4) : 0
                    return (min(max(Int(base) + step, 0), n - 1), weight)
                }
            }
        }
        let across = samples(columns)
        var result = Array(all[0..<dim])
        for down in samples(rows) {
            for side in across {
                var sum = [Float](repeating: 0, count: dim)
                for (y, wy) in down { for (x, wx) in side { let start = (1 + y * n + x) * dim, w = wy * wx; for c in 0..<dim { sum[c] += w * all[start + c] } } }
                result += sum
            }
        }
        return result
    }

    // MARK: From the encoder's layers to depth, as [1, channels, height, width]

    private func decode(_ b: Builder, _ taps: [MPSGraphTensor], _ rows: Int, _ columns: Int) -> MPSGraphTensor {
        let g = b.graph, head = "depth_head.", scratch = head + "scratch.", c = Self.channels, width = Self.width
        var layers = taps.enumerated().map { i, tap -> MPSGraphTensor in
            let x = g.sliceTensor(b.norm(tap, "pretrained.norm", epsilon: 1e-6), dimension: 1, start: 1, length: rows * columns, name: nil)
            let image = g.transpose(g.reshape(x, shape: [1, rows, columns, Self.dim].ns, name: nil), permutation: [0, 3, 1, 2], name: nil)
            return convolve(b, image, head + "projects.\(i)", Self.dim, c[i], kernel: 1)
        }
        layers[0] = enlarge(b, layers[0], head + "resize_layers.0", c[0], by: 4)
        layers[1] = enlarge(b, layers[1], head + "resize_layers.1", c[1], by: 2)
        layers[3] = convolve(b, layers[3], head + "resize_layers.3", c[3], c[3], stride: 2)
        layers = (0..<4).map { convolve(b, layers[$0], scratch + "layer\($0 + 1)_rn", c[$0], width, bias: false) }

        /// x + a small network of x
        func refine(_ x: MPSGraphTensor, _ name: String) -> MPSGraphTensor {
            let y = convolve(b, g.reLU(with: x, name: nil), name + ".conv1", width, width)
            return g.addition(convolve(b, g.reLU(with: y, name: nil), name + ".conv2", width, width), x, name: nil)
        }
        func join(_ x: MPSGraphTensor, _ skip: MPSGraphTensor?, _ i: Int, _ height: Int, _ across: Int) -> MPSGraphTensor {
            let name = scratch + "refinenet\(i)", both = skip.map { g.addition(x, refine($0, name + ".resConfUnit1"), name: nil) } ?? x
            return convolve(b, resize(b, refine(both, name + ".resConfUnit2"), height, across), name + ".out_conv", width, width, kernel: 1)
        }
        var x = join(layers[3], nil, 4, rows, columns)
        x = join(x, layers[2], 3, 2 * rows, 2 * columns)
        x = g.addition(x, overTime(b, x, 2 * rows, 2 * columns), name: nil)
        x = join(x, layers[1], 2, 4 * rows, 4 * columns)
        x = join(x, layers[0], 1, 8 * rows, 8 * columns)
        x = resize(b, convolve(b, x, scratch + "output_conv1", width, 32), rows * Self.patch, columns * Self.patch)
        x = g.reLU(with: convolve(b, x, scratch + "output_conv2.0", 32, 32), name: nil)
        return g.reLU(with: convolve(b, x, scratch + "output_conv2.2", 32, 1, kernel: 1), name: nil)
    }

    private func convolve(_ b: Builder, _ x: MPSGraphTensor, _ name: String, _ from: Int, _ to: Int, kernel: Int = 3, stride: Int = 1, bias: Bool = true) -> MPSGraphTensor {
        let pad = kernel / 2
        let how = MPSGraphConvolution2DOpDescriptor(strideInX: stride, strideInY: stride, dilationRateInX: 1, dilationRateInY: 1, groups: 1, paddingLeft: pad, paddingRight: pad,
                                                    paddingTop: pad, paddingBottom: pad, paddingStyle: .explicit, dataLayout: .NCHW, weightsLayout: .OIHW)!
        let y = b.graph.convolution2D(x, weights: b.weight(name + ".weight", [to, from, kernel, kernel]), descriptor: how, name: nil)
        return bias ? b.graph.addition(y, b.graph.reshape(b.weight(name + ".bias", [to]), shape: [1, to, 1, 1].ns, name: nil), name: nil) : y
    }

    private func enlarge(_ b: Builder, _ x: MPSGraphTensor, _ name: String, _ channels: Int, by scale: Int) -> MPSGraphTensor {
        let how = MPSGraphConvolution2DOpDescriptor(strideInX: scale, strideInY: scale, dilationRateInX: 1, dilationRateInY: 1, groups: 1, paddingStyle: .explicit,
                                                    dataLayout: .NCHW, weightsLayout: .OIHW)!
        let size = x.shape!.map(\.intValue)
        let y = b.graph.convolutionTranspose2D(x, weights: b.weight(name + ".weight", [channels, channels, scale, scale]), outputShape: [1, channels, size[2] * scale, size[3] * scale].ns,
                                               descriptor: how, name: nil)
        return b.graph.addition(y, b.graph.reshape(b.weight(name + ".bias", [channels]), shape: [1, channels, 1, 1].ns, name: nil), name: nil)
    }

    private func resize(_ b: Builder, _ x: MPSGraphTensor, _ height: Int, _ width: Int) -> MPSGraphTensor {
        b.graph.resize(x, size: [height, width].ns, mode: .bilinear, centerResult: false, alignCorners: true, layout: .NCHW, name: nil)
    }

    // MARK: The network over time

    private func overTime(_ b: Builder, _ x: MPSGraphTensor, _ rows: Int, _ columns: Int) -> MPSGraphTensor {
        let g = b.graph, dim = Self.width, (small, across) = (max(1, rows / 10), max(1, columns / 10)), count = small * across
        func constant(_ values: [Float], _ shape: [Int]) -> MPSGraphTensor { g.constant(values.withUnsafeBytes { Data($0) }, shape: shape.ns, dataType: .float32) }
        /// Averages `n` values into `parts`, whose edges may overlap.
        func average(_ n: Int, _ parts: Int) -> [Float] {
            (0..<parts).flatMap { p -> [Float] in
                let range = p * n / parts..<((p + 1) * n + parts - 1) / parts
                return (0..<n).map { range.contains($0) ? 1 / Float(range.count) : 0 }
            }
        }
        let down = g.matrixMultiplication(primary: constant(average(rows, small), [1, 1, small, rows]), secondary: x, name: nil)
        let right = g.transpose(constant(average(columns, across), [1, 1, across, columns]), permutation: [0, 1, 3, 2], name: nil)
        let pooled = g.matrixMultiplication(primary: down, secondary: right, name: nil)
        func tokens(_ x: MPSGraphTensor, _ n: Int) -> MPSGraphTensor { g.transpose(g.reshape(x, shape: [dim, n].ns, name: nil), permutation: [1, 0], name: nil) }
        func image(_ x: MPSGraphTensor, _ h: Int, _ w: Int) -> MPSGraphTensor { g.reshape(g.transpose(x, permutation: [1, 0], name: nil), shape: [1, dim, h, w].ns, name: nil) }

        var y = tokens(pooled, count)
        for i in 0..<4 {
            let name = "mamba.blocks.0.\(i)."
            y = g.addition(y, mix(b, b.norm(y, name + "norm1", epsilon: 1e-5), name + "mamba.", count), name: nil)
            let hidden = b.gelu(b.linear(b.norm(y, name + "norm2", epsilon: 1e-5), name + "mlp.0", dim, 4 * dim))
            y = g.addition(y, b.linear(hidden, name + "mlp.2", 4 * dim, dim), name: nil)
        }
        let large = b.gelu(tokens(resize(b, image(y, small, across), rows, columns), rows * columns))
        return image(b.linear(large, "mamba.final_layer.1", dim, dim), rows, columns)
    }

    /// Mamba 2 on `count` tokens. Each remembers those before it, the less the further back. Written as one sum over all of them.
    private func mix(_ b: Builder, _ x: MPSGraphTensor, _ name: String, _ count: Int) -> MPSGraphTensor {
        let g = b.graph, inner = 256, heads = 8, size = inner / heads, all = b.linear(x, name + "in_proj", Self.width, 4 * inner + heads, bias: false)
        func part(_ x: MPSGraphTensor, _ start: Int, _ length: Int) -> MPSGraphTensor { g.sliceTensor(x, dimension: 1, start: start, length: length, name: nil) }
        func silu(_ x: MPSGraphTensor) -> MPSGraphTensor { g.multiplication(x, g.sigmoid(with: x, name: nil), name: nil) }
        // Each token with the three before it
        let how = MPSGraphConvolution2DOpDescriptor(strideInX: 1, strideInY: 1, dilationRateInX: 1, dilationRateInY: 1, groups: 3 * inner, paddingLeft: 3, paddingRight: 0,
                                                    paddingTop: 0, paddingBottom: 0, paddingStyle: .explicit, dataLayout: .NCHW, weightsLayout: .OIHW)!
        let line = g.reshape(g.transpose(part(all, inner, 3 * inner), permutation: [1, 0], name: nil), shape: [1, 3 * inner, 1, count].ns, name: nil)
        let kernel = g.reshape(b.weight(name + "conv1d.weight", [3 * inner, 1, 4]), shape: [3 * inner, 1, 1, 4].ns, name: nil)
        let near = g.transpose(g.reshape(g.convolution2D(line, weights: kernel, descriptor: how, name: nil), shape: [3 * inner, count].ns, name: nil), permutation: [1, 0], name: nil)
        let mixed = silu(g.addition(near, b.weight(name + "conv1d.bias", [3 * inner]), name: nil))
        let value = g.transpose(g.reshape(part(mixed, 0, inner), shape: [count, heads, size].ns, name: nil), permutation: [1, 0, 2], name: nil) // [heads, tokens, size]

        // softplus
        let steps = g.logarithm(with: g.addition(g.constant(1, dataType: .float32), g.exponent(with: g.addition(part(all, 4 * inner, heads), b.weight(name + "dt_bias", [heads]), name: nil), name: nil), name: nil), name: nil)
        let step = g.transpose(steps, permutation: [1, 0], name: nil), total = g.cumulativeSum(step, axis: 1, name: nil) // [heads, tokens]
        let since = g.subtraction(g.reshape(total, shape: [heads, count, 1].ns, name: nil), g.reshape(total, shape: [heads, 1, count].ns, name: nil), name: nil)
        let rate = g.negative(with: g.exponent(with: g.reshape(b.weight(name + "A_log", [heads]), shape: [heads, 1, 1].ns, name: nil), name: nil), name: nil)
        let earlier = (0..<count * count).map { Float($0 % count <= $0 / count ? 1 : 0) }
        let mask = g.constant(earlier.withUnsafeBytes { Data($0) }, shape: [1, count, count].ns, dataType: .float32)
        // Zero the later ones before the exponential, which would overflow
        let fading = g.multiplication(g.exponent(with: g.multiplication(g.multiplication(since, mask, name: nil), rate, name: nil), name: nil), mask, name: nil)
        let likeness = g.matrixMultiplication(primary: part(mixed, 2 * inner, inner), secondary: g.transpose(part(mixed, inner, inner), permutation: [1, 0], name: nil), name: nil)
        let share = g.multiplication(g.multiplication(fading, g.reshape(likeness, shape: [1, count, count].ns, name: nil), name: nil), g.reshape(step, shape: [heads, 1, count].ns, name: nil), name: nil)
        let own = g.multiplication(value, g.reshape(b.weight(name + "D", [heads]), shape: [heads, 1, 1].ns, name: nil), name: nil)
        let remembered = g.addition(g.matrixMultiplication(primary: share, secondary: value, name: nil), own, name: nil)
        let flat = g.reshape(g.transpose(remembered, permutation: [1, 0, 2], name: nil), shape: [count, inner].ns, name: nil)

        let gated = g.multiplication(flat, silu(part(all, 0, inner)), name: nil)
        let power = g.addition(g.mean(of: g.square(with: gated, name: nil), axes: [1], name: nil), g.constant(1e-5, dataType: .float32), name: nil)
        let even = g.multiplication(g.multiplication(gated, g.reciprocalSquareRoot(power, name: nil), name: nil), b.weight(name + "norm.weight", [inner]), name: nil)
        return b.linear(even, name + "out_proj", inner, Self.width, bias: false)
    }
}
