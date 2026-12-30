import Foundation
import simd

extension Densifier
{
    /// Splits splats with large 2D gradients in two. Gradients that cancel out between pixels count more, because the
    /// splat is then asked to be in several places at once. Those with the largest gradients go first if fewer or more have to
    /// split to end up with `atLeast` to `atMost` splats.
    static func splitLongAxes(_ state: TrainingState, step: Int, atLeast: Int = 0, atMost: Int = .max) throws
    {
        nonisolated(unsafe) let splats = state.splats
        nonisolated(unsafe) let records = state.densityRecords
        let threshold = try splitThreshold(state, atLeast: atLeast, atMost: atMost)
        let next = collect(state.model.count) { index, next in
            let splat = Splat(at: splats + index * Splat.floatCount)
            let opacity = sigmoid(splat.opacityLogit)
            if !(need(records[index]) >= threshold)
            {
                if opacity >= 0.005
                {
                    next.survivors.append(Int32(index))
                }
            }
            else if 0.8 * opacity >= 0.005
            {
                let (first, second) = halves(of: splat, opacity: opacity)
                next.children.append(.init(parent: Int32(index), splat: first))
                next.children.append(.init(parent: Int32(index), splat: second))
            }
        }
        try state.rebuild(survivors: next.survivors, children: next.children, step: step)
        nonisolated(unsafe) let rebuilt = state.densityRecords
        concurrentChunks(state.model.count) {
            for index in $0
            {
                rebuilt[index].gradientSum = 0
                rebuilt[index].absoluteGradientSum = 0
                rebuilt[index].views = 0
            }
        }
    }

    private static func need(_ record: DensityStatistics) -> Float
    {
        let views = Float(max(record.views, 1))
        let gradient = record.gradientSum / views
        let absolute = record.absoluteGradientSum / views
        let consistency = min(max((gradient + 1e-8) / (absolute + 1e-8), 0), 1)
        return absolute * (0.8 + 25 * pow(1 - consistency, 15))
    }

    /// How large the need must be for a split, so that there are neither too few nor too many
    private static func splitThreshold(_ state: TrainingState, atLeast: Int, atMost: Int) throws -> Float
    {
        let usual: Float = 7.5e-4
        guard atLeast > 0 || atMost < .max else
        {
            return usual
        }
        nonisolated(unsafe) let splats = state.splats
        nonisolated(unsafe) let records = state.densityRecords
        let count = state.model.count
        let chunkSize = 8192
        let parts = try concurrentMap((count + chunkSize - 1) / chunkSize) { chunk -> [Float] in
            let own = chunk * chunkSize..<min((chunk + 1) * chunkSize, count)
            let splittable = own.filter { 0.8 * sigmoid(splats[$0 * Splat.floatCount + 10]) >= 0.005 }
            return splittable.map { need(records[$0]) }
        }
        let needs = parts.flatMap { $0 }
        let enough = needs.count { $0 >= usual }
        let wanted = min(max(enough, atLeast - needs.count), max(atMost - needs.count, 0))
        guard wanted != enough else
        {
            return usual
        }
        let ranked = needs.filter { $0 > 0 }.sorted(by: >)
        return wanted == 0 || ranked.isEmpty ? .infinity : ranked[min(wanted, ranked.count) - 1]
    }

    /// Two smaller splats side by side along the longest axis
    private static func halves(of splat: Splat, opacity: Float) -> (Splat, Splat)
    {
        var axis = 0
        for k in 1..<3 where splat.logScale[k] > splat.logScale[axis]
        {
            axis = k
        }
        let offset = exp(splat.logScale[axis]) * splat.axes[axis]
        var half = splat
        half.logScale += 0.5 * log(1 - 0.45 * 0.45)
        half.logScale[axis] = splat.logScale[axis] + log(0.55)
        half.opacityLogit = logit(0.8 * opacity)
        var otherHalf = half
        half.position = splat.position + offset
        otherHalf.position = splat.position - offset
        return (half, otherHalf)
    }
}
