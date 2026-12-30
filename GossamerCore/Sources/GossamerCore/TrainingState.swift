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

    private static let probeStride = MemoryLayout<DetailProbe>.stride * Detail.cellCount

    /// Old buffers for the next change of the number of splats
    let spares: SpareBuffers
    /// Whether `detail` and `probes` are there
    private var remembersDetail = true
    private let device: MTLDevice

    init(
        device: MTLDevice, geometry: [Float], rest: [Float]?, motion: [Motion]? = nil, step: Int,
        reusesMemory: Bool = SpareBuffers.isWorthwhile
    ) throws
    {
        self.device = device
        spares = SpareBuffers(device: device, isEnabled: reusesMemory)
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
        probes = try zeros(Self.probeStride)
        for i in 0..<n
        {
            densityRecords[i].momentStart = Int32(step)
        }
    }

    var splats: UnsafeMutablePointer<Float> { model.geometry.contents().assumingMemoryBound(to: Float.self) }
    var densityRecords: UnsafeMutablePointer<DensityStatistics> { statistics.contents().assumingMemoryBound(to: DensityStatistics.self) }
    var detailRecords: UnsafeMutablePointer<DetailStatistics> { detail.contents().assumingMemoryBound(to: DetailStatistics.self) }
    var probeRecords: UnsafeMutablePointer<DetailProbe> { probes.contents().assumingMemoryBound(to: DetailProbe.self) }

    /// Replaces the splats by `survivors`, which keep all their data unless `history` restarts, and `children`, which start without any
    /// history. The result is in Morton order. The GPU must be idle.
    func rebuild(survivors: [Int32], children: [Child], step: Int, history: History = .kept) throws
    {
        let old = splats
        let positions = survivors.map { Splat(at: old + Int($0) * Splat.floatCount).position } + children.map(\.splat.position)
        let plan = RebuildPlan(survivors: survivors, children: children, order: mortonOrder(positions).map(Int32.init))
        // One array after another, so that only one is there twice.
        try gather(&model.geometry, plan, stride: Splat.floatCount * 4) { output, child, _ in
            child.splat.write(to: output.assumingMemoryBound(to: Float.self))
        }
        try gather(&model.rest, plan, stride: SplatModel.restCount * 4) {
            $0.copyMemory(from: $2 + Int($1.parent) * SplatModel.restCount * 4, byteCount: SplatModel.restCount * 4)
        }
        try gather(&model.motion, plan, stride: Motion.floatCount * 4) {
            $0.copyMemory(from: $2 + Int($1.parent) * Motion.floatCount * 4, byteCount: Motion.floatCount * 4)
        }
        switch history
        {
        case .kept: try gatherHistory(plan, step: step)
        case .restarted: try restartHistory(count: plan.order.count, step: step)
        }
        model.count = plan.order.count
    }

    private func gatherHistory(_ plan: RebuildPlan, step: Int) throws
    {
        try gatherHistory(&moments, plan, stride: Self.momentCount * 4)
        try gatherHistory(&squares, plan, stride: Self.squareCount * 4)
        try gatherHistory(&restMoments, plan, stride: SplatModel.restCount * 4)
        try gatherHistory(&restSquares, plan, stride: Self.restSquareCount * 4)
        try gatherHistory(&motionMoments, plan, stride: Motion.floatCount * 4)
        try gatherHistory(&motionSquares, plan, stride: Motion.floatCount * 4)
        try gather(&statistics, plan, stride: MemoryLayout<DensityStatistics>.stride) { output, _, _ in
            output.storeBytes(of: DensityStatistics(momentStart: Int32(step)), as: DensityStatistics.self)
        }
        guard remembersDetail else
        {
            return
        }
        try gatherHistory(&detail, plan, stride: MemoryLayout<DetailStatistics>.stride)
        try gatherHistory(&probes, plan, stride: Self.probeStride)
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
        let target = try spares.take(length: max(plan.order.count * stride, 4))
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
        spares.keep(buffer)
        buffer = target
    }

    /// Nothing of the old history is needed, so none of it is moved.
    private func restartHistory(count: Int, step: Int) throws
    {
        try restart(&moments, count, stride: Self.momentCount * 4)
        try restart(&squares, count, stride: Self.squareCount * 4)
        try restart(&restMoments, count, stride: SplatModel.restCount * 4)
        try restart(&restSquares, count, stride: Self.restSquareCount * 4)
        try restart(&motionMoments, count, stride: Motion.floatCount * 4)
        try restart(&motionSquares, count, stride: Motion.floatCount * 4)
        try restart(&statistics, count, stride: MemoryLayout<DensityStatistics>.stride)
        if remembersDetail
        {
            try restart(&detail, count, stride: MemoryLayout<DetailStatistics>.stride)
            try restart(&probes, count, stride: Self.probeStride)
        }
        momentsZeroedStep = step
        let records = densityRecords
        for index in 0..<count
        {
            records[index].momentStart = Int32(step)
        }
    }

    private func restart(_ buffer: inout MTLBuffer, _ count: Int, stride: Int) throws
    {
        spares.keep(buffer)
        buffer = try spares.take(length: max(count * stride, 4))
        nonisolated(unsafe) let bytes = buffer.contents()
        concurrentChunks(count) { memset(bytes + $0.lowerBound * stride, 0, $0.count * stride) }
    }

    /// Gives back the memory for detail, which is a third of all, once it is no longer measured. The GPU must be idle.
    func forgetDetail() throws
    {
        guard remembersDetail else
        {
            return
        }
        guard let none = device.makeBuffer(length: 4, options: .storageModeShared) else
        {
            throw GossamerError.gpu("cannot allocate 4 bytes")
        }
        remembersDetail = false
        detail = none
        probes = none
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
}

/// Runs `body` on all cores over consecutive ranges covering `0..<count`.
func concurrentChunks(_ count: Int, size: Int = 8192, _ body: @Sendable (Range<Int>) -> Void)
{
    DispatchQueue.concurrentPerform(iterations: (count + size - 1) / size) { body($0 * size..<min(($0 + 1) * size, count)) }
}
