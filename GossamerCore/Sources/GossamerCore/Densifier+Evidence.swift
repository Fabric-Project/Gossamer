import Foundation
import simd

extension Densifier
{
    /// What decisions about splats are based on. Asking the state's buffers for their contents once per splat would take far longer than the
    /// decisions, for all cores would wait for each other.
    struct Evidence: @unchecked Sendable // Only read from
    {
        private let splats: UnsafePointer<Float>
        private let densities: UnsafePointer<DensityStatistics>
        private let details: UnsafePointer<DetailStatistics>
        private let squares: UnsafePointer<Float>
        private let momentsZeroedStep: Int
        private let step: Int
        /// Up to which size a splat is cloned instead of split
        private let smallScale: Float

        init(_ state: TrainingState, step: Int, radius: Float)
        {
            splats = UnsafePointer(state.splats)
            densities = UnsafePointer(state.densityRecords)
            details = UnsafePointer(state.detailRecords)
            squares = UnsafePointer(state.squares.contents().assumingMemoryBound(to: Float.self))
            momentsZeroedStep = state.momentsZeroedStep
            self.step = step
            smallScale = 0.001 * radius
        }

        func decision(on index: Int) -> Decision
        {
            let record = densities[index]
            let detail = details[index]
            let splat = Splat(at: splats + index * Splat.floatCount)
            let views = Float(max(record.views, 1))
            let gradient = record.gradientSum / views
            let absolute = record.absoluteGradientSum / views
            let measured = Float(detail.views)
            let high = Float(detail.high) / max(measured, 1)
            let low = Float(detail.low) / max(measured, 1)
            let lacksDetail = high > 0.8 && gradient >= 1e-5
            let isSmall = exp(splat.logScale.max()) <= smallScale
            var decision = Decision()
            decision.clone = measured > 0 && isSmall && (lacksDetail || gradient >= 2e-4)
            decision.split = measured > 0 && !isSmall && (lacksDetail || absolute >= 2e-4)
            decision.prune = (measured > 0 && low > 0.8) || record.everVisible == 0
            if !decision.prune, !lacksDetail, !decision.clone, !decision.split
            {
                decision.score = score(index, opacity: sigmoid(splat.opacityLogit))
            }
            return decision
        }

        /// Loss increase expected from removing the splat, from how strongly the loss follows its opacity
        private func score(_ index: Int, opacity: Float) -> Float
        {
            let square = squares[index * TrainingState.squareCount + 10]
            guard opacity >= 0.05, square > 0 else
            {
                return .infinity
            }
            let start = max(Int(densities[index].momentStart), momentsZeroedStep)
            let age = Double(max(step - start, 1))
            return square / Float(1 - pow(Optimizer.beta2, age)) / max((1 - opacity) * (1 - opacity), 1e-6)
        }
    }
}
