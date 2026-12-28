import Foundation
import MetalPerformanceShadersGraph

/// Builds the graph of `PPISPController`: the network, what a photo looks like with its answer, and how it learns.
final class PPISPControllerBuilder
{
    /// What the network and the training are fed
    let image: MPSGraphTensor
    let exposure: MPSGraphTensor
    let photo: MPSGraphTensor
    let time: MPSGraphTensor

    private(set) var random: SeededRandom
    private let graph: MPSGraph
    private let side: Int
    private let batch: NSNumber
    private var variables: [(handle: MPSGraphTensor, value: MPSGraphTensor)] = []

    init(_ graph: MPSGraph, side: Int, batch: Int, seed: UInt64)
    {
        self.graph = graph
        self.side = side
        self.batch = batch as NSNumber
        random = SeededRandom(state: seed)
        let size = side as NSNumber
        image = graph.placeholder(shape: [self.batch, size, size, 3], dataType: .float32, name: nil)
        exposure = graph.placeholder(shape: [self.batch, 1], dataType: .float32, name: nil)
        photo = graph.placeholder(shape: [self.batch, side * side as NSNumber, 3], dataType: .float32, name: nil)
        time = graph.placeholder(shape: [1], dataType: .float32, name: nil)
    }

    // MARK: The network

    /// The parameters of each photo. Scenes differ little in brightness. Unless that is what the network sees first, it learns to
    /// ignore its input.
    func answer(_ brightness: (mean: Double, spread: Double)) -> MPSGraphTensor
    {
        let seen = times(minus(image, number(brightness.mean)), number(1 / max(brightness.spread, 1e-3)))
        let colors = layer(graph.reshape(seen, shape: [-1, 3], name: nil), 3, 16)
        let picture = graph.reshape(colors, shape: [batch, side as NSNumber, side as NSNumber, 16], name: nil)
        let small = relu(graph.maxPooling2D(withSourceTensor: picture, descriptor: pool(3), name: nil))
        let deep = layer(relu(layer(graph.reshape(small, shape: [-1, 16], name: nil), 16, 32)), 32, 64)
        let fields = graph.reshape(deep, shape: [batch, side / 3 as NSNumber, side / 3 as NSNumber, 64], name: nil)
        let means = graph.avgPooling2D(withSourceTensor: fields, descriptor: pool(side / 15), name: nil)
        let summary = graph.reshape(means, shape: [batch, 1600], name: nil)
        let first = relu(layer(graph.concatTensors([summary, exposure], dimension: 1, name: nil), 1601, 128))
        let last = relu(layer(relu(layer(first, 128, 128)), 128, 128))
        return layer(last, 128, PPISP.photoCount, zero: true) // Starts from no change
    }

    private func layer(_ input: MPSGraphTensor, _ from: Int, _ to: Int, zero: Bool = false) -> MPSGraphTensor
    {
        let bound = zero ? 0 : 1 / Float(from).squareRoot()
        let weights = variable([from, to], bound)
        let offsets = variable([1, to], bound)
        return plus(graph.matrixMultiplication(primary: input, secondary: weights, name: nil), offsets)
    }

    private func variable(_ shape: [Int], _ bound: Float) -> MPSGraphTensor
    {
        let values = (0..<shape.reduce(1, *)).map { _ in bound * Float.random(in: -1...1, using: &random) }
        let handle = graph.variable(
            with: values.withUnsafeBytes { Data($0) }, shape: shape.map { $0 as NSNumber }, dataType: .float32, name: nil)
        let value = graph.read(handle, name: nil)
        variables.append((handle, value))
        return value
    }

    private func pool(_ size: Int) -> MPSGraphPooling2DOpDescriptor
    {
        MPSGraphPooling2DOpDescriptor(
            kernelWidth: size, kernelHeight: size, strideInX: size, strideInY: size, paddingStyle: .explicit, dataLayout: .NHWC)!
    }

    // MARK: What a photo looks like

    /// How much `image`, developed with `answer`, differs from `photo`. The same as develop() in PPISP.metal.
    func loss(_ answer: MPSGraphTensor, falloff: [Float], curve: [Float]) -> MPSGraphTensor
    {
        let area = side * side
        let linear = relu(graph.reshape(image, shape: [batch, area as NSNumber, 3], name: nil))
        let light = times(times(linear, constant(falloff, [1, area, 3])), graph.exponentBase2(with: parameter(answer, 0), name: nil))
        let colors = moveColors(light, answer)
        let developed = colors.enumerated().map { channel, color in
            applyCurve(color, Array(curve[channel * 4..<channel * 4 + 4]))
        }
        let difference = minus(graph.concatTensors(developed, dimension: 2, name: nil), photo)
        return graph.mean(of: graph.square(with: difference, name: nil), axes: [0, 1, 2], name: nil)
    }

    /// One parameter of each photo
    private func parameter(_ answer: MPSGraphTensor, _ index: Int) -> MPSGraphTensor
    {
        graph.reshape(part(answer, index), shape: [batch, 1, 1], name: nil)
    }

    /// Moves chromaticities along with the triangle of the three primaries and white.
    private func moveColors(_ light: MPSGraphTensor, _ answer: MPSGraphTensor) -> [MPSGraphTensor]
    {
        let ends = triangle(answer)
        let byBlue = volume(ends[3], ends[1], ends[2])
        let red = times(part(light, 0), over(volume(ends[0], ends[3], ends[2]), byBlue))
        let green = times(part(light, 1), over(volume(ends[0], ends[1], ends[3]), byBlue))
        let blue = part(light, 2)
        let x = plus(plus(times(blue, ends[0].x), times(red, ends[1].x)), times(green, ends[2].x))
        let y = plus(plus(times(blue, ends[0].y), times(red, ends[1].y)), times(green, ends[2].y))
        let total = plus(plus(part(light, 0), part(light, 1)), part(light, 2))
        let sum = plus(plus(blue, red), green)
        let scale = over(total, plus(sum, number(1e-5)))
        return [times(x, scale), times(y, scale), times(minus(minus(sum, x), y), scale)]
    }

    /// Where blue, red, green and white end up
    private func triangle(_ answer: MPSGraphTensor) -> [(x: MPSGraphTensor, y: MPSGraphTensor)]
    {
        let sources = [(0.0, 0.0), (1, 0), (0, 1), (1.0 / 3, 1.0 / 3)]
        return zip(PPISP.strengths, sources).enumerated().map { index, pair in
            let (strength, source) = pair
            let first = parameter(answer, 1 + 2 * index)
            let second = parameter(answer, 2 + 2 * index)
            let x = plus(times(number(strength.0), first), times(number(strength.1), second))
            let y = plus(times(number(strength.1), first), times(number(strength.2), second))
            return (plus(x, number(source.0)), plus(y, number(source.1)))
        }
    }

    /// Twice the area of a triangle, which equals the volume that three (x, y, 1) span
    private func volume(
        _ p: (x: MPSGraphTensor, y: MPSGraphTensor), _ q: (x: MPSGraphTensor, y: MPSGraphTensor),
        _ r: (x: MPSGraphTensor, y: MPSGraphTensor)
    ) -> MPSGraphTensor
    {
        minus(times(minus(q.x, p.x), minus(r.y, p.y)), times(minus(r.x, p.x), minus(q.y, p.y)))
    }

    /// `curve` is toe, shoulder, gamma and center.
    private func applyCurve(_ color: MPSGraphTensor, _ curve: [Float]) -> MPSGraphTensor
    {
        let (toe, shoulder, gamma, center) = (curve[0], curve[1], curve[2], curve[3])
        let x = clamp(color, 0)
        let split = shoulder * center / (toe + (shoulder - toe) * center)
        let low = times(number(Double(split)), power(clamp(times(x, number(Double(1 / center))), 1e-5), toe))
        let toWhite = times(minus(number(1), x), number(Double(1 / (1 - center))))
        let high = minus(number(1), times(number(Double(1 - split)), power(clamp(toWhite, 1e-5), shoulder)))
        // Selecting has no gradient here.
        let isLow = graph.cast(graph.lessThanOrEqualTo(x, number(Double(center)), name: nil), to: .float32, name: nil)
        return power(clamp(plus(times(isLow, low), times(minus(number(1), isLow), high)), 1e-5), gamma)
    }

    // MARK: Learning

    /// One step of Adam for all variables
    func updates(_ loss: MPSGraphTensor, steps: Int) -> [MPSGraphOperation]
    {
        let gradients = graph.gradients(of: loss, with: variables.map(\.value), name: nil)
        return variables.flatMap { handle, value in update(handle, value, gradients[value]!, steps: steps) }
    }

    private func update(_ handle: MPSGraphTensor, _ value: MPSGraphTensor, _ gradient: MPSGraphTensor, steps: Int) -> [MPSGraphOperation]
    {
        let shape = value.shape!
        let zeros = Data(count: shape.reduce(1) { $0 * $1.intValue } * 4)
        let moment = graph.variable(with: zeros, shape: shape, dataType: .float32, name: nil)
        let square = graph.variable(with: zeros, shape: shape, dataType: .float32, name: nil)
        let newMoment = plus(times(moment, number(0.9)), times(gradient, number(0.1)))
        let newSquare = plus(times(square, number(0.999)), times(graph.square(with: gradient, name: nil), number(0.001)))
        let first = minus(number(1), graph.power(number(0.9), time, name: nil))
        let second = minus(number(1), graph.power(number(0.999), time, name: nil))
        let rate = times(number(0.003), graph.power(number(0.05), over(time, number(Double(steps))), name: nil))
        let spread = plus(graph.squareRoot(with: over(newSquare, second), name: nil), number(1e-8))
        let step = over(times(rate, over(newMoment, first)), spread)
        return [
            graph.assign(moment, tensor: newMoment, name: nil), graph.assign(square, tensor: newSquare, name: nil),
            graph.assign(handle, tensor: minus(value, step), name: nil)
        ]
    }

    // MARK: Short names

    private func number(_ value: Double) -> MPSGraphTensor
    {
        graph.constant(value, dataType: .float32)
    }

    private func constant(_ values: [Float], _ shape: [Int]) -> MPSGraphTensor
    {
        graph.constant(values.withUnsafeBytes { Data($0) }, shape: shape.map { $0 as NSNumber }, dataType: .float32)
    }

    private func plus(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor
    {
        graph.addition(a, b, name: nil)
    }

    private func minus(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor
    {
        graph.subtraction(a, b, name: nil)
    }

    private func times(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor
    {
        graph.multiplication(a, b, name: nil)
    }

    private func over(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor
    {
        graph.division(a, b, name: nil)
    }

    private func power(_ a: MPSGraphTensor, _ exponent: Float) -> MPSGraphTensor
    {
        graph.power(a, number(Double(exponent)), name: nil)
    }

    private func relu(_ a: MPSGraphTensor) -> MPSGraphTensor
    {
        graph.reLU(with: a, name: nil)
    }

    /// At least `low`, at most 1
    private func clamp(_ a: MPSGraphTensor, _ low: Double) -> MPSGraphTensor
    {
        graph.minimum(graph.maximum(a, number(low), name: nil), number(1), name: nil)
    }

    /// One value of the last dimension
    private func part(_ a: MPSGraphTensor, _ index: Int) -> MPSGraphTensor
    {
        graph.sliceTensor(a, dimension: -1, start: index, length: 1, name: nil)
    }
}
