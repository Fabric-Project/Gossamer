// Times one view's forward and backward pass on synthetic scenes, for both ways of accumulating gradients.
// Run with: swift run -c release kata-bench
import Foundation
import KataCore
import Metal

struct Generator: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state ^= state << 13
        state ^= state >> 7
        state ^= state << 17
        return state
    }
}

let camera = Camera(focal: [1040, 1040], center: [618.5, 411], width: 1237, height: 822)

/// Splats spread evenly through the view frustum, with log-normal sizes around `pixels` (standard deviation on screen).
func scene(count: Int, pixels: Float) -> [Splat] {
    var rng = Generator(state: 42)
    func uniform(_ range: ClosedRange<Float>) -> Float { .random(in: range, using: &rng) }
    func normal() -> Float { sqrt(-2 * log(uniform(1e-6...1))) * cos(uniform(0...(2 * .pi))) }
    return (0..<count).map { _ in
        let z = uniform(2...20)
        let size = log(pixels * z / camera.focal.x)
        return Splat(position: [uniform(-0.6...0.6) * z, uniform(-0.4...0.4) * z, z],
                     logScale: [size + 0.8 * normal(), size + 0.8 * normal(), size + 0.8 * normal() - 1],
                     rotation: [normal(), normal(), normal(), normal()], opacityLogit: 1.5 * normal(),
                     dc: [normal(), normal(), normal()])
    }
}

func median(_ values: [Double]) -> Double { values.sorted()[values.count / 2] }

let device = MTLCreateSystemDefaultDevice()!
let rasterizer = try Rasterizer(device: device)
print("\(device.name), \(camera.width)x\(camera.height), median GPU milliseconds of 5 runs")
for (name, count, pixels) in [("small splats", 1_500_000, Float(0.8)), ("medium splats", 1_500_000, 2), ("large splats", 700_000, 5)] {
    let splats = scene(count: count, pixels: pixels)
    var samples: [Accumulation: [String: [Double]]] = [:]
    var order: [String] = []
    for run in 0..<6 {
        for accumulation in Accumulation.allCases {
            _ = try rasterizer.gradients(splats, camera: camera, settings: RenderSettings(), accumulation: accumulation) { image in
                image.map { SIMD4($0.x - 0.5, $0.y - 0.5, $0.z - 0.5, 0) }
            }
            if run == 0 { continue } // Warm-up: allocations and shader loading.
            order = rasterizer.timings.map(\.stage)
            for (stage, seconds) in rasterizer.timings { samples[accumulation, default: [:]][stage, default: []].append(seconds * 1000) }
        }
    }
    let pairs = Double(rasterizer.pairCount)
    print("\n\(name): \(count) splats, \(rasterizer.pairCount) pairs (\(String(format: "%.1f", pairs / Double(count))) per splat)")
    print("stage".padding(toLength: 18, withPad: " ", startingAt: 0) + "    atomic   records")
    var totals = [0.0, 0.0]
    for stage in order {
        let times = [Accumulation.atomic, .records].map { median(samples[$0]![stage]!) }
        totals[0] += times[0]
        totals[1] += times[1]
        print(stage.padding(toLength: 18, withPad: " ", startingAt: 0) + String(format: "%10.2f%10.2f", times[0], times[1]))
    }
    print("total".padding(toLength: 18, withPad: " ", startingAt: 0) + String(format: "%10.2f%10.2f", totals[0], totals[1]))
}
