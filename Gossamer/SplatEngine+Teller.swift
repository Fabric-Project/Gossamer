import Foundation
import GossamerCore
import Metal
import QuartzCore
import Synchronization

@available(iOS 18, *) extension SplatEngine
{
    /// Passes on progress, but not more often than the window needs. Throws once the job was stopped.
    final class Teller
    {
        private var last = Date.distantPast, lastStep: Int?
        private let engine: SplatEngine, report: @Sendable (Event) -> Void
        init(_ engine: SplatEngine, _ report: @escaping @Sendable (Event) -> Void)
        {
            self.engine = engine
            self.report = report
        }

        func tell(_ progress: Progress) throws
        {
            try engine.checkStopped()
            guard progress.step != lastStep || Date().timeIntervalSince(last) > 0.2 else
            {
                return
            }
            last = Date()
            lastStep = progress.step
            report(.progress(progress))
        }
    }
}
