import Foundation
import Metal
import MetalPerformanceShadersGraph

/// PPISP's controller: a small network that looks at what the splats show, and tells which exposure and colors the camera would have
/// chosen there. For views that no photo was taken from. One per lens, learned after the splats from the photos of that lens.
///
/// The authors run it on whole images. Its layers only look at single pixels and at means over 25 fields, so a small copy will do.
final class PPISPController
{
    /// Images are squeezed into this many pixels each way.
    static let side = 90
    private static let batch = 8

    private let graph = MPSGraph()
    private let queue: MTLCommandQueue
    private let device: MPSGraphDevice
    private let image, exposure, answer: MPSGraphTensor

    /// `falloff` is what the lens leaves of the light at each pixel, RGB. `curve` holds 4 values per channel.
    init(device: MTLDevice, examples: [Example], falloff: [Float], curve: [Float], steps: Int, seed: UInt64) throws
    {
        guard let queue = device.makeCommandQueue() else
        {
            throw GossamerError.gpu("no command queue")
        }
        self.queue = queue
        self.device = MPSGraphDevice(mtlDevice: device)
        let builder = PPISPControllerBuilder(graph, side: Self.side, batch: Self.batch, seed: seed)
        image = builder.image
        exposure = builder.exposure
        answer = builder.answer(Self.brightness(examples))
        let loss = builder.loss(answer, falloff: falloff, curve: curve)
        let updates = builder.updates(loss, steps: steps)
        var batches = ExampleBatches(count: examples.count, random: builder.random)
        for step in 1...max(steps, 1)
        {
            try autoreleasepool {
                let batch = batches.next(Self.batch).map { examples[$0] }
                let feeds = [
                    image: try data(batch.flatMap(\.image), [Self.batch, Self.side, Self.side, 3]),
                    builder.photo: try data(batch.flatMap(\.photo), [Self.batch, Self.side * Self.side, 3]),
                    exposure: try data(batch.map(\.exposure), [Self.batch, 1]), builder.time: try data([Float(step)], [1])
                ]
                _ = graph.run(with: queue, feeds: feeds, targetTensors: [loss], targetOperations: updates)
            }
        }
    }

    /// Mean and spread of all values in the images
    private static func brightness(_ examples: [Example]) -> (mean: Double, spread: Double)
    {
        let count = Double(examples.count * side * side * 3)
        let mean = examples.reduce(0) { $0 + Double($1.image.reduce(0, +)) } / count
        let squares = examples.reduce(0) { $0 + $1.image.reduce(0) { $0 + pow(Double($1) - mean, 2) } }
        return (mean, (squares / count).squareRoot())
    }

    private func data(_ values: [Float], _ shape: [Int]) throws -> MPSGraphTensorData
    {
        MPSGraphTensorData(
            device: device, data: values.withUnsafeBytes { Data($0) }, shape: shape.map { $0 as NSNumber }, dataType: .float32)
    }

    /// The parameters of a photo that shows `image`
    func predict(_ image: [Float], exposure stops: Float) throws -> [Double]
    {
        let result = graph.run(
            with: queue,
            feeds: [
                self.image: try data(Array(repeatElement(image, count: Self.batch).joined()), [Self.batch, Self.side, Self.side, 3]),
                exposure: try data([Float](repeating: stops, count: Self.batch), [Self.batch, 1])
            ] as [MPSGraphTensor: MPSGraphTensorData],
            targetTensors: [answer], targetOperations: nil)
        var values = [Float](repeating: 0, count: Self.batch * PPISP.photoCount)
        result[answer]!.mpsndarray().readBytes(&values, strideBytes: nil)
        return values.prefix(PPISP.photoCount).map(Double.init)
    }

    /// Means of equal fields of an image, RGB
    static func squeeze(width: Int, height: Int, _ pixel: (Int) -> SIMD3<Float>) -> [Float]
    {
        var output: [Float] = []
        output.reserveCapacity(side * side * 3)
        for y in 0..<side
        {
            for x in 0..<side
            {
                let (left, top) = (x * width / side, y * height / side)
                let (right, bottom) = (max((x + 1) * width / side, left + 1), max((y + 1) * height / side, top + 1))
                var sum = SIMD3<Float>.zero
                for v in top..<bottom
                {
                    for u in left..<right
                    {
                        sum += pixel(v * width + u)
                    }
                }
                sum /= Float((right - left) * (bottom - top))
                output += [sum.x, sum.y, sum.z]
            }
        }
        return output
    }
}
