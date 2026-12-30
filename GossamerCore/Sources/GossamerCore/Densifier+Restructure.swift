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
        try state.rebuild(survivors: next.survivors, children: next.children, step: step, history: .restarted)
    }

    private static func decide(_ state: TrainingState, step: Int, radius: Float) throws -> [Decision]
    {
        let evidence = Evidence(state, step: step, radius: radius)
        let chunkSize = 8192
        let count = state.model.count
        return try concurrentMap((count + chunkSize - 1) / chunkSize) { chunk in
            (chunk * chunkSize..<min((chunk + 1) * chunkSize, count)).map(evidence.decision)
        }.flatMap { $0 }
    }

    /// Marks the `wanted` splats that matter least, but never all that may be removed.
    private static func pruneLeastNeeded(_ decisions: inout [Decision], _ wanted: Int)
    {
        let candidates = decisions.indices.filter { decisions[$0].score < .infinity }
        let removed = min(wanted, candidates.count - 1)
        guard removed > 0 else
        {
            return
        }
        // Scores are not negative, so their bits sort as they do.
        for place in RadixOrder(codes: candidates.map { UInt64(max(decisions[$0].score, 0).bitPattern) }).sorted()[..<removed]
        {
            decisions[candidates[place]].prune = true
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
