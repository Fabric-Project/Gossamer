import Foundation
import Metal
import MetalPerformanceShadersGraph

/// PPISP's controller: a small network that looks at what the splats show, and tells which exposure and colors the camera would have
/// chosen there. For views that no photo was taken from. One per lens, learned after the splats from the photos of that lens.
///
/// The authors run it on whole images. Its layers only look at single pixels and at means over 25 fields, so a small copy will do.
final class PPISPController {
    /// Images are squeezed into this many pixels each way.
    static let side = 90
    private static let batch = 8

    struct Example {
        /// RGB of what the splats show, and of the photo
        var image, photo: [Float]
        /// In stops, compared with the other photos, if the files tell
        var exposure: Float
    }

    private let graph = MPSGraph()
    private let queue: MTLCommandQueue
    private let device: MPSGraphDevice
    private let image, exposure, answer: MPSGraphTensor

    /// `falloff` is what the lens leaves of the light at each pixel, RGB. `curve` holds 4 values per channel.
    init(device: MTLDevice, examples: [Example], falloff: [Float], curve: [Float], steps: Int, seed: UInt64) throws {
        guard let queue = device.makeCommandQueue() else { throw GossamerError.gpu("no command queue") }
        self.queue = queue
        self.device = MPSGraphDevice(mtlDevice: device)
        let g = graph, side = Self.side, area = side * side
        var random = SeededRandom(state: seed), variables: [(handle: MPSGraphTensor, value: MPSGraphTensor)] = []
        func number(_ v: Double) -> MPSGraphTensor { g.constant(v, dataType: .float32) }
        func constant(_ v: [Float], _ shape: [Int]) -> MPSGraphTensor { g.constant(v.withUnsafeBytes { Data($0) }, shape: shape.map { $0 as NSNumber }, dataType: .float32) }
        func plus(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor { g.addition(a, b, name: nil) }
        func minus(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor { g.subtraction(a, b, name: nil) }
        func times(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor { g.multiplication(a, b, name: nil) }
        func layer(_ x: MPSGraphTensor, _ from: Int, _ to: Int, zero: Bool = false) -> MPSGraphTensor {
            func variable(_ shape: [Int]) -> MPSGraphTensor {
                let bound = zero ? 0 : 1 / Float(from).squareRoot(), values = (0..<shape.reduce(1, *)).map { _ in bound * Float.random(in: -1...1, using: &random) }
                let made = g.variable(with: values.withUnsafeBytes { Data($0) }, shape: shape.map { $0 as NSNumber }, dataType: .float32, name: nil)
                variables.append((made, g.read(made, name: nil)))
                return variables.last!.value
            }
            return g.addition(g.matrixMultiplication(primary: x, secondary: variable([from, to]), name: nil), variable([1, to]), name: nil)
        }
        func relu(_ x: MPSGraphTensor) -> MPSGraphTensor { g.reLU(with: x, name: nil) }
        func pool(_ size: Int) -> MPSGraphPooling2DOpDescriptor {
            MPSGraphPooling2DOpDescriptor(kernelWidth: size, kernelHeight: size, strideInX: size, strideInY: size, paddingStyle: .explicit, dataLayout: .NHWC)!
        }

        let n = Self.batch as NSNumber
        image = g.placeholder(shape: [n, side as NSNumber, side as NSNumber, 3], dataType: .float32, name: nil)
        exposure = g.placeholder(shape: [n, 1], dataType: .float32, name: nil)
        // Scenes differ little in brightness. Unless that is what the network sees first, it learns to ignore its input.
        let values = Double(examples.count * area * 3), mean = examples.reduce(0) { $0 + Double($1.image.reduce(0, +)) } / values
        let spread = (examples.reduce(0) { $0 + $1.image.reduce(0) { $0 + pow(Double($1) - mean, 2) } } / values).squareRoot()
        let seen = times(minus(image, number(mean)), number(1 / max(spread, 1e-3)))
        var x = g.reshape(layer(g.reshape(seen, shape: [-1, 3], name: nil), 3, 16), shape: [n, side as NSNumber, side as NSNumber, 16], name: nil)
        x = relu(g.maxPooling2D(withSourceTensor: x, descriptor: pool(3), name: nil))
        x = layer(relu(layer(g.reshape(x, shape: [-1, 16], name: nil), 16, 32)), 32, 64)
        x = g.reshape(x, shape: [n, side / 3 as NSNumber, side / 3 as NSNumber, 64], name: nil)
        x = g.reshape(g.avgPooling2D(withSourceTensor: x, descriptor: pool(side / 15), name: nil), shape: [n, 1600], name: nil)
        x = relu(layer(g.concatTensors([x, exposure], dimension: 1, name: nil), 1601, 128))
        x = relu(layer(relu(layer(x, 128, 128)), 128, 128))
        answer = layer(x, 128, PPISP.photoCount, zero: true) // Starts from no change

        // The same as develop() in PPISP.metal
        let photo = g.placeholder(shape: [n, area as NSNumber, 3], dataType: .float32, name: nil)
        func part(_ x: MPSGraphTensor, _ k: Int) -> MPSGraphTensor { g.sliceTensor(x, dimension: -1, start: k, length: 1, name: nil) }
        func own(_ k: Int) -> MPSGraphTensor { g.reshape(part(answer, k), shape: [n, 1, 1], name: nil) }
        func over(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor { g.division(a, b, name: nil) }
        func clamp(_ x: MPSGraphTensor, _ low: Double) -> MPSGraphTensor {
            g.minimum(g.maximum(x, number(low), name: nil), number(1), name: nil)
        }
        func power(_ a: MPSGraphTensor, _ b: Float) -> MPSGraphTensor { g.power(a, number(Double(b)), name: nil) }
        let light = times(times(relu(g.reshape(image, shape: [n, area as NSNumber, 3], name: nil)), constant(falloff, [1, area, 3])), g.exponentBase2(with: own(0), name: nil))
        let offsets = PPISP.strengths.enumerated().map { k, s in
            (plus(times(number(s.0), own(1 + 2 * k)), times(number(s.1), own(2 + 2 * k))), plus(times(number(s.1), own(1 + 2 * k)), times(number(s.2), own(2 + 2 * k))))
        }
        let sources = [(0.0, 0.0), (1, 0), (0, 1), (1.0 / 3, 1.0 / 3)], ends = zip(offsets, sources).map { (plus($0.0, number($1.0)), plus($0.1, number($1.1))) }
        /// Twice the area of a triangle, which equals the volume that three (x, y, 1) span
        func volume(_ a: Int, _ b: Int, _ c: Int) -> MPSGraphTensor {
            let (p, q, r) = (ends[a], ends[b], ends[c])
            return minus(times(minus(q.0, p.0), minus(r.1, p.1)), times(minus(r.0, p.0), minus(q.1, p.1)))
        }
        let byBlue = volume(3, 1, 2), red = times(part(light, 0), over(volume(0, 3, 2), byBlue)), green = times(part(light, 1), over(volume(0, 1, 3), byBlue)), blue = part(light, 2)
        let mx = plus(plus(times(blue, ends[0].0), times(red, ends[1].0)), times(green, ends[2].0))
        let my = plus(plus(times(blue, ends[0].1), times(red, ends[1].1)), times(green, ends[2].1))
        let total = plus(plus(part(light, 0), part(light, 1)), part(light, 2)), sum = plus(plus(blue, red), green), scale = over(total, plus(sum, number(1e-5)))
        let moved = [times(mx, scale), times(my, scale), times(minus(minus(sum, mx), my), scale)]
        let developed = (0..<3).map { c -> MPSGraphTensor in
            let (toe, shoulder, gamma, center) = (curve[c * 4], curve[c * 4 + 1], curve[c * 4 + 2], curve[c * 4 + 3]), x = clamp(moved[c], 0)
            let a = shoulder * center / (toe + (shoulder - toe) * center)
            let low = times(number(Double(a)), power(clamp(times(x, number(Double(1 / center))), 1e-5), toe))
            let high = minus(number(1), times(number(Double(1 - a)), power(clamp(times(minus(number(1), x), number(Double(1 / (1 - center)))), 1e-5), shoulder)))
            let isLow = g.cast(g.lessThanOrEqualTo(x, number(Double(center)), name: nil), to: .float32, name: nil) // Selecting has no gradient here
            return power(clamp(plus(times(isLow, low), times(minus(number(1), isLow), high)), 1e-5), gamma)
        }
        let loss = g.mean(of: g.square(with: minus(g.concatTensors(developed, dimension: 2, name: nil), photo), name: nil), axes: [0, 1, 2], name: nil)

        // Adam
        let gradients = g.gradients(of: loss, with: variables.map(\.value), name: nil), time = g.placeholder(shape: [1], dataType: .float32, name: nil)
        var updates: [MPSGraphOperation] = []
        for (handle, v) in variables {
            let shape = v.shape!, zeros = Data(count: shape.reduce(1) { $0 * $1.intValue } * 4), gradient = gradients[v]!
            let moment = g.variable(with: zeros, shape: shape, dataType: .float32, name: nil), square = g.variable(with: zeros, shape: shape, dataType: .float32, name: nil)
            let m = plus(times(moment, number(0.9)), times(gradient, number(0.1))), s = plus(times(square, number(0.999)), times(g.square(with: gradient, name: nil), number(0.001)))
            let first = minus(number(1), g.power(number(0.9), time, name: nil)), second = minus(number(1), g.power(number(0.999), time, name: nil))
            let step = over(times(times(number(0.003), g.power(number(0.05), over(time, number(Double(steps))), name: nil)), over(m, first)), plus(g.squareRoot(with: over(s, second), name: nil), number(1e-8)))
            updates += [g.assign(moment, tensor: m, name: nil), g.assign(square, tensor: s, name: nil), g.assign(handle, tensor: minus(v, step), name: nil)]
        }
        var stack: [Int] = []
        let count = Self.batch
        for i in 1...max(steps, 1) {
            try autoreleasepool {
                var batch: [Example] = []
                while batch.count < count {
                    if stack.isEmpty { stack = Array(examples.indices).shuffled(using: &random) }
                    batch.append(examples[stack.removeLast()])
                }
                let feeds = [image: try data(batch.flatMap(\.image), [count, side, side, 3]), photo: try data(batch.flatMap(\.photo), [count, area, 3]),
                             exposure: try data(batch.map(\.exposure), [count, 1]), time: try data([Float(i)], [1])]
                _ = g.run(with: queue, feeds: feeds, targetTensors: [loss], targetOperations: updates)
            }
        }
    }

    private func data(_ values: [Float], _ shape: [Int]) throws -> MPSGraphTensorData {
        MPSGraphTensorData(device: device, data: values.withUnsafeBytes { Data($0) }, shape: shape.map { $0 as NSNumber }, dataType: .float32)
    }

    /// The parameters of a photo that shows `image`
    func predict(_ image: [Float], exposure stops: Float) throws -> [Double] {
        let result = graph.run(with: queue, feeds: [self.image: try data(Array(repeatElement(image, count: Self.batch).joined()), [Self.batch, Self.side, Self.side, 3]),
                                                       exposure: try data([Float](repeating: stops, count: Self.batch), [Self.batch, 1])] as [MPSGraphTensor: MPSGraphTensorData],
                               targetTensors: [answer], targetOperations: nil)
        var values = [Float](repeating: 0, count: Self.batch * PPISP.photoCount)
        result[answer]!.mpsndarray().readBytes(&values, strideBytes: nil)
        return values.prefix(PPISP.photoCount).map(Double.init)
    }

    /// Means of equal fields of an image, RGB
    static func squeeze(width: Int, height: Int, _ pixel: (Int) -> SIMD3<Float>) -> [Float] {
        var output: [Float] = []
        output.reserveCapacity(side * side * 3)
        for y in 0..<side { for x in 0..<side {
            let (left, top) = (x * width / side, y * height / side), (right, bottom) = (max((x + 1) * width / side, left + 1), max((y + 1) * height / side, top + 1))
            var sum = SIMD3<Float>.zero
            for v in top..<bottom { for u in left..<right { sum += pixel(v * width + u) } }
            sum /= Float((right - left) * (bottom - top))
            output += [sum.x, sum.y, sum.z]
        } }
        return output
    }
}
