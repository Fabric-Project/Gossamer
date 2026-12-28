import Dispatch
import Foundation
import Metal
import simd

/// Splats plus everything training remembers about them.
final class TrainingState
{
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

    init(device: MTLDevice, geometry: [Float], rest: [Float]?, motion: [Motion]? = nil, step: Int) throws
    {
        self.device = device
        model = try SplatModel(device: device, geometry: geometry, rest: rest, motion: motion)
        let n = model.count
        func zeros(_ bytes: Int) throws -> MTLBuffer
        {
            guard let buffer = device.makeBuffer(length: max(n * bytes, 4), options: .storageModeShared) else
            {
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
        for i in 0..<n
        {
            densityRecords[i].momentStart = Int32(step)
        }
    }

    var splats: UnsafeMutablePointer<Float> { model.geometry.contents().assumingMemoryBound(to: Float.self) }
    var densityRecords: UnsafeMutablePointer<DensityStatistics> { statistics.contents().assumingMemoryBound(to: DensityStatistics.self) }
    var detailRecords: UnsafeMutablePointer<DetailStatistics> { detail.contents().assumingMemoryBound(to: DetailStatistics.self) }
    var probeRecords: UnsafeMutablePointer<DetailProbe> { probes.contents().assumingMemoryBound(to: DetailProbe.self) }

    /// Replaces the splats by `survivors`, which keep all their data, and `children`, which start without any history.
    /// The result is in Morton order. The GPU must be idle.
    func rebuild(survivors: [Int32], children: [Child], step: Int) throws
    {
        let old = splats
        let positions = survivors.map { Splat(at: old + Int($0) * Splat.floatCount).position } + children.map(\.splat.position)
        let plan = RebuildPlan(survivors: survivors, children: children, order: mortonOrder(positions).map(Int32.init))
        // One array after another, each to new memory of just the right size, so that only one is there twice.
        try gather(&model.geometry, plan, stride: Splat.floatCount * 4) { output, child, _ in
            child.splat.write(to: output.assumingMemoryBound(to: Float.self))
        }
        try gather(&model.rest, plan, stride: SplatModel.restCount * 4) {
            $0.copyMemory(from: $2 + Int($1.parent) * SplatModel.restCount * 4, byteCount: SplatModel.restCount * 4)
        }
        try gather(&model.motion, plan, stride: Motion.floatCount * 4) {
            $0.copyMemory(from: $2 + Int($1.parent) * Motion.floatCount * 4, byteCount: Motion.floatCount * 4)
        }
        try gatherHistory(&moments, plan, stride: Self.momentCount * 4)
        try gatherHistory(&squares, plan, stride: Self.squareCount * 4)
        try gatherHistory(&restMoments, plan, stride: SplatModel.restCount * 4)
        try gatherHistory(&restSquares, plan, stride: Self.restSquareCount * 4)
        try gatherHistory(&motionMoments, plan, stride: Motion.floatCount * 4)
        try gatherHistory(&motionSquares, plan, stride: Motion.floatCount * 4)
        try gather(&statistics, plan, stride: MemoryLayout<DensityStatistics>.stride) { output, _, _ in
            output.storeBytes(of: DensityStatistics(momentStart: Int32(step)), as: DensityStatistics.self)
        }
        try gatherHistory(&detail, plan, stride: MemoryLayout<DetailStatistics>.stride)
        try gatherHistory(&probes, plan, stride: MemoryLayout<DetailProbe>.stride * Detail.cellCount)
        model.count = plan.order.count
    }

    /// New splats start with zeros.
    private func gatherHistory(_ buffer: inout MTLBuffer, _ plan: RebuildPlan, stride: Int) throws
    {
        try gather(&buffer, plan, stride: stride) { output, _, _ in memset(output, 0, stride) }
    }

    /// `child` writes the data of a new splat, and also gets the old buffer.
    private func gather(
        _ buffer: inout MTLBuffer, _ plan: RebuildPlan, stride: Int,
        child: @Sendable (UnsafeMutableRawPointer, Child, UnsafeRawPointer) -> Void
    ) throws
    {
        let length = max(plan.order.count * stride, 4)
        guard let target = autoreleasepool(invoking: { device.makeBuffer(length: length, options: .storageModeShared) }) else
        {
            throw GossamerError.gpu("cannot allocate \(plan.order.count) splats")
        }
        nonisolated(unsafe) let from = UnsafeRawPointer(buffer.contents())
        nonisolated(unsafe) let to = target.contents()
        concurrentChunks(plan.order.count) { range in
            for i in range
            {
                let source = Int(plan.order[i])
                let output = to + i * stride
                if source < plan.survivors.count
                {
                    output.copyMemory(from: from + Int(plan.survivors[source]) * stride, byteCount: stride)
                }
                else
                {
                    child(output, plan.children[source - plan.survivors.count], from)
                }
            }
        }
        buffer = target
    }

    func zeroMoments(step: Int)
    {
        momentsZeroedStep = step
        for (buffer, floats) in [
            (moments, Self.momentCount), (squares, Self.squareCount), (restMoments, SplatModel.restCount),
            (restSquares, Self.restSquareCount), (motionMoments, Motion.floatCount), (motionSquares, Motion.floatCount)
        ]
        {
            memset(buffer.contents(), 0, model.count * floats * 4)
        }
    }

    func zeroStatistics()
    {
        memset(statistics.contents(), 0, model.count * MemoryLayout<DensityStatistics>.stride)
        memset(detail.contents(), 0, model.count * MemoryLayout<DetailStatistics>.stride)
        memset(probes.contents(), 0, model.count * MemoryLayout<DetailProbe>.stride * Detail.cellCount)
    }
}

/// Runs `body` on all cores over consecutive ranges covering `0..<count`.
func concurrentChunks(_ count: Int, size: Int = 8192, _ body: @Sendable (Range<Int>) -> Void)
{
    DispatchQueue.concurrentPerform(iterations: (count + size - 1) / size) { body($0 * size..<min(($0 + 1) * size, count)) }
}
