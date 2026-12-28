import Foundation
import GossamerCore
import Metal
import QuartzCore
import Synchronization

@available(iOS 18, *) extension Viewport
{
    /// A moving splat that plays in a loop, or stands still at a moment.
    struct Playback
    {
        var length: Double, moment = 0.0
        /// When it began to play from `moment`. Nil while it stands still.
        var began: CFTimeInterval?
        /// Whether every new image asks for the next one. Training draws by itself, and has better things to do.
        var isSmooth = false

        var now: Double { began.map { (moment + CACurrentMediaTime() - $0).truncatingRemainder(dividingBy: length) } ?? moment }
    }
}
