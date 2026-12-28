import Foundation
import simd

/// The events that change the number of splats, on the CPU. The GPU must be idle.
enum Densifier
{
    static func sigmoid(_ x: Float) -> Float
    {
        1 / (1 + exp(-x))
    }

    static func logit(_ x: Float) -> Float
    {
        log(x / (1 - x))
    }

    /// Decides for every splat on all cores, keeping the results in order.
    static func collect(_ count: Int, _ body: @Sendable (Int, inout Generation) -> Void) -> Generation
    {
        let chunkSize = 8192
        let parts = try! concurrentMap((count + chunkSize - 1) / chunkSize) { chunk in
            var part = Generation()
            for splat in chunk * chunkSize..<min((chunk + 1) * chunkSize, count)
            {
                body(splat, &part)
            }
            return part
        }
        return Generation(survivors: parts.flatMap(\.survivors), children: parts.flatMap(\.children))
    }

    static func decayOpacity(_ state: TrainingState, step: Int)
    {
        nonisolated(unsafe) let splats = state.splats
        concurrentChunks(state.model.count) {
            for i in $0
            {
                let opacity = i * Splat.floatCount + 10
                splats[opacity] = logit(0.9 * sigmoid(splats[opacity]))
            }
        }
        state.zeroMoments(step: step)
    }

    static func prune(_ state: TrainingState) throws
    {
        nonisolated(unsafe) let splats = state.splats
        let kept = collect(state.model.count) { splat, next in
            if sigmoid(splats[splat * Splat.floatCount + 10]) >= 0.05
            {
                next.survivors.append(Int32(splat))
            }
        }
        try state.rebuild(survivors: kept.survivors, children: [], step: 0)
    }
}
