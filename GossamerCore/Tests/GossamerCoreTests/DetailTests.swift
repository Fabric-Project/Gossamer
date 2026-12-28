import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct DetailTests
{
    let gpu = try! GPU(device: MTLCreateSystemDefaultDevice()!)

    static func photo(width: Int = 160, height: Int = 120, _ value: (Int, Int) -> Double) -> Photo
    {
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0..<height
        {
            for x in 0..<width
            {
                for c in 0..<3
                {
                    bytes[(y * width + x) * 4 + c] = UInt8(value(x, y))
                }
            }
        }
        return Photo(width: width, height: height, rgba: bytes)
    }

    func map(_ photo: Photo) throws -> [Float]
    {
        try Detail(gpu: gpu).encodeMap(gpu.upload(photo.rgba, as: "photo"), width: photo.width, height: photo.height)
            .array(of: Float.self, count: photo.width * photo.height)
    }

    /// The map holds 1 / (size of the dominant detail), between 1 for the finest scale and 1 / 3.375 for the coarsest.
    @Test func finerStripesGiveHigherFrequencies() throws
    {
        let centers = try [2.5, 6, 12, 24].map { (period: Double) -> Float in
            let angle = 2 * Double.pi / period
            let values = try map(Self.photo { x, y in 127 + 100 * sin(angle * (Double(x) * 0.8 + Double(y) * 0.6)) })
            // Single pixels dip where the stripes cross their mean, so average over a patch.
            var sum: Float = 0
            for y in 48..<72
            {
                sum += values[(y * 160 + 68)..<(y * 160 + 92)].reduce(0, +)
            }
            return sum / 576
        }
        #expect(centers == centers.sorted(by: >), "\(centers)")
        #expect(centers[0] > 0.8 && centers[0] <= 1.01)
        #expect(centers[3] < 0.4 && centers[3] > 0.25)
    }

    @Test func flatAreasHaveNoFrequency() throws
    {
        let values = try map(Self.photo { x, _ in x < 60 ? 127 + 100 * sin(Double(x)) : 127 })
        #expect(values[60 * 160 + 20] > 0.5)
        #expect(values[60 * 160 + 130] < 0.01)
    }

    /// A splat in front of a uniform map, where every count follows from its projected size.
    @Test func statisticsMeasureProjectedSizeAgainstTheMap() throws
    {
        let rasterizer = try Rasterizer(gpu: gpu)
        let detail = try Detail(gpu: gpu)
        // 100 px per unit at depth 1, centered; the second splat sits near the right edge.
        let camera = Camera(focal: [100, 100], center: [80, 60], width: 160, height: 120)
        func splat(_ x: Float, _ scale: SIMD3<Float>, opacity: Float) -> Splat
        {
            Splat(
                position: [x, 0, 1], logScale: [log(scale.x), log(scale.y), log(scale.z)], rotation: [1, 0, 0, 0], opacityLogit: opacity,
                dc: .zero)
        }
        let splats = [
            splat(0, [0.2, 0.01, 0.001], opacity: 3), splat(0.7, [0.2, 0.02, 0.001], opacity: 3),
            splat(-0.5, [0.05, 0.05, 0.05], opacity: -3)
        ]
        let state = try TrainingState(device: gpu.device, geometry: splats.flatMap(\.floats), rest: nil, step: 0)
        let (pass, image) = try rasterizer.render(state.model, camera: camera, degree: 0, settings: RenderSettings())
        let gradient = try gpu.upload([SIMD4<Float>](repeating: [1, -2, 3, 0], count: 160 * 120), as: "gradient")
        _ = try rasterizer.encodeBackward(pass, image: image, imageGradient: gradient, slots: 1, statistics: true)
        let map = try gpu.upload([Float](repeating: 0.5, count: 160 * 120), as: "map")
        try detail.encodeStatistics(state, pass: pass, rasterizer: rasterizer, map: map, imageGradient: gradient, seed: 1)
        let stats = state.detail.array(of: DetailStatistics.self, count: 3)

        // 20 px * 0.5 = 10 cycles: ceil(sqrt(10)) = 4 along x; the other axes are 1 px or less.
        #expect(stats[0].split.x == 4 && stats[0].split.y == 1 && stats[0].split.z == 1)
        #expect(stats[0].views == 1 && stats[0].high == 1 && stats[0].low == 0)
        #expect(stats[2].views == 0, "opacity is below the threshold")

        let cells = state.probes.array(of: DetailProbe.self, count: 3 * 27)
        let probes = (0..<3).map { Array(cells[$0 * 27..<($0 + 1) * 27]) }
        #expect(probes[0].allSatisfy { $0.seen == 1 && $0.high == 1 && $0.loss > 0 })
        // Cells are 9 x + 3 y + z. The second splat's x = +1 probes are 90 px right of the center, outside the image.
        #expect(probes[1].enumerated().allSatisfy { ($0.offset >= 18) == ($0.element.seen == 0) })
        #expect(probes[2].allSatisfy { $0.seen == 0 })
    }
}
