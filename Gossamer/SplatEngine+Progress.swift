import Foundation
import GossamerCore
import Metal
import QuartzCore
import Synchronization

@available(iOS 18, *) extension SplatEngine
{
    /// How far a job is. Still and moving splats take different steps.
    struct Progress: Sendable
    {
        var step: Int
        /// Share of the step that is done.
        var fraction: Double
        /// Seconds until the splat is done, as far as can be told.
        var remaining: Double

        init(step: Int, fraction: Double, remaining: Double)
        {
            self.step = step
            self.fraction = fraction
            self.remaining = remaining
        }

        init(_ p: SplatProgress)
        {
            step = p.step.rawValue
            fraction = p.fraction
            remaining = p.remaining
        }
        #if os(macOS)
            init(_ p: MovieProgress)
            {
                step = p.step.rawValue
                fraction = p.fraction
                remaining = p.remaining
            }
        #endif
    }
}
