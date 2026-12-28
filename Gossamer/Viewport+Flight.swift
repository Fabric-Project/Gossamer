import Foundation
import GossamerCore
import Metal
import QuartzCore
import Synchronization

extension Viewport
{
    struct Flight { var from: Orbit, to: Orbit, start: CFTimeInterval }
}
