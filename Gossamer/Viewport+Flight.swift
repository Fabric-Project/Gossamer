import Foundation
import GossamerCore
import Metal
import QuartzCore
import Synchronization

@available(iOS 18, *) extension Viewport
{
    struct Flight { var from: Orbit, to: Orbit, start: CFTimeInterval }
}
