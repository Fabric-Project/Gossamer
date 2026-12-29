import Foundation
import GossamerCore
import Metal
import QuartzCore
import Synchronization

@available(iOS 18, *) extension Viewport
{
    /// The window sizes the layer, the engine draws into it. Core Animation allows both from any thread.
    struct Surface: @unchecked Sendable { let layer: CAMetalLayer }
}
