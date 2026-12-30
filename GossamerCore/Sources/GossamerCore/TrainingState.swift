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
    /// Moves data on the GPU if there, or else on all CPU cores. All arrays are moved in one go, so it is only used while memory is plentiful.
    var gatherer: SplatGatherer?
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
    /// history. The result is in Morton order. The GPU must be idle. If this throws, the state can't be used anymore.
    func rebuild(survivors: [Int32], children: [Child], step: Int, history: History = .kept) throws
    {
        let plan = RebuildPlan(survivors: survivors, children: children, order: mortonOrder(positions(survivors, children)).map(Int32.init))
        // The CPU's part comes first, for then it must wait for the GPU to be done with these buffers.
        try gather(&model.geometry, plan, stride: Splat.floatCount * 4) { output, child, _ in
            child.splat.write(to: output.assumingMemoryBound(to: Float.self))
        }
        if history == .kept
        {
            try gather(&statistics, plan, stride: MemoryLayout<DensityStatistics>.stride) { output, _, _ in
                output.storeBytes(of: DensityStatistics(momentStart: Int32(step)), as: DensityStatistics.self)
            }
        }
        let load = spares.hasRoom ? try gatherer?.load(plan) : nil
        try move(&model.rest, plan, load, stride: SplatModel.restCount * 4, children: .parent)
        try move(&model.motion, plan, load, stride: Motion.floatCount * 4, children: .parent)
        if history == .kept
        {
            try moveHistory(plan, load)
        }
        try load?.wait()
        if history == .restarted
        {
            try restartHistory(count: plan.order.count, step: step)
        }
        model.count = plan.order.count
    }

    /// Of the survivors, then of the children
    private func positions(_ survivors: [Int32], _ children: [Child]) -> [SIMD3<Float>]
    {
        nonisolated(unsafe) let old = splats
        let count = survivors.count + children.count
        return [SIMD3<Float>](unsafeUninitializedCapacity: count) { buffer, filled in
            nonisolated(unsafe) let positions = buffer
            concurrentChunks(count) { range in
                for i in range
                {
                    let isChild = i >= survivors.count
                    let position =
                        isChild ? children[i - survivors.count].splat.position : Splat(at: old + Int(survivors[i]) * Splat.floatCount).position
                    positions.initializeElement(at: i, to: position)
                }
            }
            filled = count
        }
    }

    /// All but the statistics
    private func moveHistory(_ plan: RebuildPlan, _ load: SplatGatherer.Load?) throws
    {
        try move(&moments, plan, load, stride: Self.momentCount * 4, children: .zero)
        try move(&squares, plan, load, stride: Self.squareCount * 4, children: .zero)
        try move(&restMoments, plan, load, stride: SplatModel.restCount * 4, children: .zero)
        try move(&restSquares, plan, load, stride: Self.restSquareCount * 4, children: .zero)
        try move(&motionMoments, plan, load, stride: Motion.floatCount * 4, children: .zero)
        try move(&motionSquares, plan, load, stride: Motion.floatCount * 4, children: .zero)
        guard remembersDetail else
        {
            return
        }
        try move(&detail, plan, load, stride: MemoryLayout<DetailStatistics>.stride, children: .zero)
        try move(&probes, plan, load, stride: Self.probeStride, children: .zero)
    }

    /// With a `load`, the GPU only does it by the time its `wait` returns.
    private func move(
        _ buffer: inout MTLBuffer, _ plan: RebuildPlan, _ load: SplatGatherer.Load?, stride: Int, children: SplatGatherer.Children
    ) throws
    {
        guard let load else
        {
            return try gather(&buffer, plan, stride: stride) { output, child, old in
                switch children
                {
                case .zero: memset(output, 0, stride)
                case .parent: output.copyMemory(from: old + Int(child.parent) * stride, byteCount: stride)
                }
            }
        }
        let target = try spares.take(length: max(plan.order.count * stride, 4))
        try load.move(buffer, to: target, stride: stride, children: children)
        // A later move may write to it, for the GPU does one after another.
        spares.keep(buffer)
        buffer = target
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
