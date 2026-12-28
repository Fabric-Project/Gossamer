import Foundation
import simd

extension Densifier
{
    /// Splits or clones splats that are coarser than the detail they cover, prunes those that are much finer, never
    /// seen, or hardly matter, then restarts the optimizer. `fraction` of all splats is removed for mattering least, or more
    /// if there are more than `atMost`. Those with the largest gradients split first if not all can.
    static func restructure(_ state: TrainingState, step: Int, radius: Float, removing fraction: Double, atMost: Int = .max) throws
    {
        let count = state.model.count
        var decisions = try decide(state, step: step, radius: radius)
        pruneLeastNeeded(&decisions, max(Int(fraction * Double(count)), count - atMost))
        var next = carryOut(decisions, state)
        if next.count > atMost
        {
            let records = state.densityRecords
            next.limit(to: atMost) { records[$0].absoluteGradientSum / Float(max(records[$0].views, 1)) }
        }
        try state.rebuild(survivors: next.survivors, children: next.children, step: step)
        state.zeroMoments(step: step)
        state.zeroStatistics()
        for index in 0..<state.model.count
        {
            state.densityRecords[index].momentStart = Int32(step)
        }
    }

    private static func decide(_ state: TrainingState, step: Int, radius: Float) throws -> [Decision]
    {
        nonisolated(unsafe) let state = state
        let chunkSize = 8192
        let count = state.model.count
        return try concurrentMap((count + chunkSize - 1) / chunkSize) { chunk in
            (chunk * chunkSize..<min((chunk + 1) * chunkSize, count)).map { decide(state, $0, step: step, radius: radius) }
        }.flatMap { $0 }
    }

    private static func decide(_ state: TrainingState, _ index: Int, step: Int, radius: Float) -> Decision
    {
        let record = state.densityRecords[index]
        let detail = state.detailRecords[index]
        let splat = Splat(at: state.splats + index * Splat.floatCount)
        let views = Float(max(record.views, 1))
        let gradient = record.gradientSum / views
        let absolute = record.absoluteGradientSum / views
        let measured = Float(detail.views)
        let high = Float(detail.high) / max(measured, 1)
        let low = Float(detail.low) / max(measured, 1)
        let lacksDetail = high > 0.8 && gradient >= 1e-5
        let isSmall = exp(splat.logScale.max()) <= 0.001 * radius
        var decision = Decision()
        decision.clone = measured > 0 && isSmall && (lacksDetail || gradient >= 2e-4)
        decision.split = measured > 0 && !isSmall && (lacksDetail || absolute >= 2e-4)
        decision.prune = (measured > 0 && low > 0.8) || record.everVisible == 0
        if !decision.prune, !lacksDetail, !decision.clone, !decision.split
        {
            decision.score = score(state, index, opacity: sigmoid(splat.opacityLogit), step: step)
        }
        return decision
    }

    /// Loss increase expected from removing the splat, from how strongly the loss follows its opacity
    private static func score(_ state: TrainingState, _ index: Int, opacity: Float, step: Int) -> Float
    {
        let squares = state.squares.contents().assumingMemoryBound(to: Float.self)
        let square = squares[index * TrainingState.squareCount + 10]
        guard opacity >= 0.05, square > 0 else
        {
            return .infinity
        }
        let start = max(Int(state.densityRecords[index].momentStart), state.momentsZeroedStep)
        let age = Double(max(step - start, 1))
        return square / Float(1 - pow(Optimizer.beta2, age)) / max((1 - opacity) * (1 - opacity), 1e-6)
    }

    /// Marks the `wanted` splats that matter least, but never all that may be removed.
    private static func pruneLeastNeeded(_ decisions: inout [Decision], _ wanted: Int)
    {
        var candidates = decisions.indices.filter { decisions[$0].score < .infinity }
        let removed = min(wanted, candidates.count - 1)
        guard removed > 0 else
        {
            return
        }
        candidates.sort { decisions[$0].score < decisions[$1].score }
        for index in candidates[..<removed]
        {
            decisions[index].prune = true
        }
    }

    private static func carryOut(_ decisions: [Decision], _ state: TrainingState) -> Generation
    {
        nonisolated(unsafe) let splats = state.splats
        nonisolated(unsafe) let details = state.detailRecords
        nonisolated(unsafe) let probes = state.probeRecords
        return collect(state.model.count) { index, next in
            var splat = Splat(at: splats + index * Splat.floatCount)
            guard sigmoid(splat.opacityLogit) >= 0.05 else
            {
                return
            }
            splat.opacityLogit = logit(min(sigmoid(splat.opacityLogit), 0.8))
            splats[index * Splat.floatCount + 10] = splat.opacityLogit
            var children: [Splat] = decisions[index].clone ? [splat] : []
            var pieces: [Splat] = []
            if decisions[index].split
            {
                pieces = SplatGrid(splat, split: details[index].split).pieces(probes + index * Detail.cellCount)
            }
            children += pieces
            next.children += children.map { .init(parent: Int32(index), splat: $0) }
            if pieces.isEmpty && !decisions[index].prune
            {
                next.survivors.append(Int32(index))
            }
        }
    }
}
