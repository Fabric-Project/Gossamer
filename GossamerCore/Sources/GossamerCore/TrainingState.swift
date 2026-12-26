import Dispatch
import Foundation
import Metal
import simd

/// Matches `DensityStatistics` in Optimizer.metal.
struct DensityStatistics {
    var gradientSum: Float = 0, absoluteGradientSum: Float = 0
    var views: UInt32 = 0, everVisible: UInt32 = 0
    var momentStart: Int32 = 0
}

/// Splats plus everything training remembers about them.
final class TrainingState {
    /// A new splat made from an existing one, whose harmonics it copies.
    struct Child {
        var parent: Int32
        var splat: Splat
    }

    static let momentCount = 14, squareCount = 12, restSquareCount = 15

    let model: SplatModel
    private(set) var moments, squares, restMoments, restSquares, motionMoments, motionSquares, statistics, detail, probes: MTLBuffer
    /// Limits of a moving splat's duration in seconds.
    var durations: ClosedRange<Float> = 0.02...2
    /// How far splats may reach along any of their axes (standard deviation)
    var longestScale = Float.infinity
    /// Last step at which all moments were reset.
    var momentsZeroedStep = 0

    private let device: MTLDevice

    init(device: MTLDevice, geometry: [Float], rest: [Float]?, motion: [Motion]? = nil, step: Int) throws {
        self.device = device
        model = try SplatModel(device: device, geometry: geometry, rest: rest, motion: motion)
        let n = model.count
        func zeros(_ bytes: Int) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(length: max(n * bytes, 4), options: .storageModeShared) else {
                throw GossamerError.gpu("cannot allocate \(n) splats")
            }
            return buffer // New shared buffers are zero-filled.
        }
        moments = try zeros(Self.momentCount * 4)
        squares = try zeros(Self.squareCount * 4)
        restMoments = try zeros(SplatModel.restCount * 4)
        restSquares = try zeros(Self.restSquareCount * 4)
        motionMoments = try zeros(Motion.floatCount * 4)
        motionSquares = try zeros(Motion.floatCount * 4)
        statistics = try zeros(MemoryLayout<DensityStatistics>.stride)
        detail = try zeros(MemoryLayout<DetailStatistics>.stride)
        probes = try zeros(MemoryLayout<DetailProbe>.stride * Detail.cellCount)
        for i in 0..<n { densityRecords[i].momentStart = Int32(step) }
    }

    var splats: UnsafeMutablePointer<Float> { model.geometry.contents().assumingMemoryBound(to: Float.self) }
    var densityRecords: UnsafeMutablePointer<DensityStatistics> { statistics.contents().assumingMemoryBound(to: DensityStatistics.self) }
    var detailRecords: UnsafeMutablePointer<DetailStatistics> { detail.contents().assumingMemoryBound(to: DetailStatistics.self) }
    var probeRecords: UnsafeMutablePointer<DetailProbe> { probes.contents().assumingMemoryBound(to: DetailProbe.self) }

    /// Replaces the splats by `survivors`, which keep all their data, and `children`, which start without any history.
    /// The result is in Morton order. The GPU must be idle.
    func rebuild(survivors: [Int32], children: [Child], step: Int) throws {
        let old = splats
        let positions = survivors.map { i in SIMD3(old[Int(i) * 14], old[Int(i) * 14 + 1], old[Int(i) * 14 + 2]) } + children.map(\.splat.position)
        let order = mortonOrder(positions).map(Int32.init)

        // One array after another, each to new memory of just the right size, so that only one is there twice.
        func gather(_ buffer: inout MTLBuffer, stride: Int, child: @Sendable (UnsafeMutableRawPointer, Child, UnsafeRawPointer) -> Void) throws {
            let length = max(order.count * stride, 4)
            guard let target = autoreleasepool(invoking: { device.makeBuffer(length: length, options: .storageModeShared) }) else {
                throw GossamerError.gpu("cannot allocate \(order.count) splats")
            }
            nonisolated(unsafe) let (from, to) = (UnsafeRawPointer(buffer.contents()), target.contents())
            concurrentChunks(order.count) { range in
                for i in range {
                    let source = Int(order[i]), output = to + i * stride
                    if source < survivors.count {
                        output.copyMemory(from: from + Int(survivors[source]) * stride, byteCount: stride)
                    } else {
                        child(output, children[source - survivors.count], from)
                    }
                }
            }
            buffer = target
        }
        try gather(&model.geometry, stride: 56) { output, child, _ in child.splat.write(to: output.assumingMemoryBound(to: Float.self)) }
        try gather(&model.rest, stride: SplatModel.restCount * 4) { $0.copyMemory(from: $2 + Int($1.parent) * SplatModel.restCount * 4, byteCount: SplatModel.restCount * 4) }
        try gather(&model.motion, stride: Motion.floatCount * 4) { $0.copyMemory(from: $2 + Int($1.parent) * Motion.floatCount * 4, byteCount: Motion.floatCount * 4) }
        func gatherHistory(_ buffer: inout MTLBuffer, stride: Int) throws {
            try gather(&buffer, stride: stride) { output, _, _ in memset(output, 0, stride) }
        }
        try gatherHistory(&moments, stride: Self.momentCount * 4)
        try gatherHistory(&squares, stride: Self.squareCount * 4)
        try gatherHistory(&restMoments, stride: SplatModel.restCount * 4)
        try gatherHistory(&restSquares, stride: Self.restSquareCount * 4)
        try gatherHistory(&motionMoments, stride: Motion.floatCount * 4)
        try gatherHistory(&motionSquares, stride: Motion.floatCount * 4)
        try gather(&statistics, stride: MemoryLayout<DensityStatistics>.stride) { output, _, _ in
            output.storeBytes(of: DensityStatistics(momentStart: Int32(step)), as: DensityStatistics.self)
        }
        try gatherHistory(&detail, stride: MemoryLayout<DetailStatistics>.stride)
        try gatherHistory(&probes, stride: MemoryLayout<DetailProbe>.stride * Detail.cellCount)
        model.count = order.count
    }

    func zeroMoments(step: Int) {
        momentsZeroedStep = step
        for (buffer, floats) in [(moments, Self.momentCount), (squares, Self.squareCount), (restMoments, SplatModel.restCount), (restSquares, Self.restSquareCount),
                                 (motionMoments, Motion.floatCount), (motionSquares, Motion.floatCount)] {
            memset(buffer.contents(), 0, model.count * floats * 4)
        }
    }

    func zeroStatistics() {
        memset(statistics.contents(), 0, model.count * MemoryLayout<DensityStatistics>.stride)
        memset(detail.contents(), 0, model.count * MemoryLayout<DetailStatistics>.stride)
        memset(probes.contents(), 0, model.count * MemoryLayout<DetailProbe>.stride * Detail.cellCount)
    }
}

/// Runs `body` on all cores over consecutive ranges covering `0..<count`.
func concurrentChunks(_ count: Int, size: Int = 8192, _ body: @Sendable (Range<Int>) -> Void) {
    DispatchQueue.concurrentPerform(iterations: (count + size - 1) / size) { body($0 * size..<min(($0 + 1) * size, count)) }
}
