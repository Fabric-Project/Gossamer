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
        restMoments = try zeros(SplatModel.restStride)
        restSquares = try zeros(Self.restSquareCount * 4)
        motionMoments = try zeros(model.moves ? Motion.floatCount * 4 : 0)
        motionSquares = try zeros(model.moves ? Motion.floatCount * 4 : 0)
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
    /// history. The result is in Morton order after a restart. Otherwise the splats stay in their order, new ones where
    /// their parents were, for which both lists must be in that order. The GPU must be idle. If this throws, the state can't be used anymore.
    func rebuild(survivors: [Int32], children: [Child], step: Int, history: History = .kept) throws
    {
        // Decisions leave splats in their order, so sorting them all is only worth it where most change.
        let order = history == .kept ? Self.besideParents(survivors, children) : mortonOrder(positions(survivors, children)).map(Int32.init)
        let plan = RebuildPlan(survivors: survivors, children: children, order: order)
        // Otherwise the CPU does it.
        let load = spares.hasRoom ? try gatherer?.load(plan) : nil
        try moveSplats(plan, load, history == .kept ? DensityStatistics(momentStart: Int32(step)) : nil)
        try move(&model.rest, plan, load, stride: SplatModel.restStride, children: .parent)
        try move(&model.motion, plan, load, stride: Motion.floatCount * 4, children: .parent)
        if history == .kept
        {
            try moveHistory(plan, load)
        }
        else
        {
            try restartHistory(count: plan.order.count, step: step, load)
        }
        try load?.wait()
        model.count = plan.order.count
        model.boxes = nil
    }

    /// The splats, and their statistics if new ones get `fresh`
    private func moveSplats(_ plan: RebuildPlan, _ load: SplatGatherer.Load?, _ fresh: DensityStatistics?) throws
    {
        guard let load else
        {
            try gather(&model.geometry, plan, stride: Splat.floatCount * 4) { output, child, _ in
                child.splat.write(to: output.assumingMemoryBound(to: Float.self))
            }
            if let fresh
            {
                try gather(&statistics, plan, stride: MemoryLayout<DensityStatistics>.stride) { output, _, _ in
                    output.storeBytes(of: fresh, as: DensityStatistics.self)
                }
            }
            return
        }
        let splats = try load.upload(floats(of: plan.children), as: "new splats")
        try move(&model.geometry, plan, load, stride: Splat.floatCount * 4, children: splats)
        if let fresh
        {
            let records = try load.upload([DensityStatistics](repeating: fresh, count: plan.children.count), as: "new statistics")
            try move(&statistics, plan, load, stride: MemoryLayout<DensityStatistics>.stride, children: records)
        }
    }

    private func floats(of children: [Child]) -> [Float]
    {
        [Float](unsafeUninitializedCapacity: children.count * Splat.floatCount) { buffer, filled in
            nonisolated(unsafe) let floats = buffer
            concurrentChunks(children.count) {
                for index in $0
                {
                    children[index].splat.write(to: floats.baseAddress! + index * Splat.floatCount)
                }
            }
            filled = children.count * Splat.floatCount
        }
    }

    /// Keeps splats in their order, with new ones where their parents were. Both lists must be in the order of the splats.
    static func besideParents(_ survivors: [Int32], _ children: [Child]) -> [Int32]
    {
        [Int32](unsafeUninitializedCapacity: survivors.count + children.count) { order, count in
            var survivor = 0
            var child = 0
            count = survivors.count + children.count
            for place in 0..<count
            {
                let isSurvivor = child == children.count || survivor < survivors.count && survivors[survivor] <= children[child].parent
                order.initializeElement(at: place, to: Int32(isSurvivor ? survivor : survivors.count + child))
                survivor += isSurvivor ? 1 : 0
                child += isSurvivor ? 0 : 1
            }
        }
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
        try move(&restMoments, plan, load, stride: SplatModel.restStride, children: .zero)
        try move(&restSquares, plan, load, stride: Self.restSquareCount * 4, children: .zero)
        if model.moves
        {
            try move(&motionMoments, plan, load, stride: Motion.floatCount * 4, children: .zero)
            try move(&motionSquares, plan, load, stride: Motion.floatCount * 4, children: .zero)
        }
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
            let copies = if case .parent = children { true } else { false }
            return try gather(&buffer, plan, stride: stride) { output, child, old in
                if copies
                {
                    output.copyMemory(from: old + Int(child.parent) * stride, byteCount: stride)
                }
                else
                {
                    memset(output, 0, stride)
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
    private func restartHistory(count: Int, step: Int, _ load: SplatGatherer.Load?) throws
    {
        momentsZeroedStep = step
        try restart(&moments, count, stride: Self.momentCount * 4, load)
        try restart(&squares, count, stride: Self.squareCount * 4, load)
        try restart(&restMoments, count, stride: SplatModel.restStride, load)
        try restart(&restSquares, count, stride: Self.restSquareCount * 4, load)
        if model.moves
        {
            try restart(&motionMoments, count, stride: Motion.floatCount * 4, load)
            try restart(&motionSquares, count, stride: Motion.floatCount * 4, load)
        }
        try restart(&statistics, count, stride: MemoryLayout<DensityStatistics>.stride, load)
        if remembersDetail
        {
            try restart(&detail, count, stride: MemoryLayout<DetailStatistics>.stride, load)
            try restart(&probes, count, stride: Self.probeStride, load)
        }
    }

    private func restart(_ buffer: inout MTLBuffer, _ count: Int, stride: Int, _ load: SplatGatherer.Load?) throws
    {
        spares.keep(buffer)
        buffer = try spares.take(length: max(count * stride, 4))
        if let load
        {
            return try load.clear(buffer, length: count * stride)
        }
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
            (moments, Self.momentCount), (squares, Self.squareCount), (restMoments, SplatModel.restStride / 4),
            (restSquares, Self.restSquareCount), (motionMoments, model.moves ? Motion.floatCount : 0), (motionSquares, model.moves ? Motion.floatCount : 0)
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
