import Foundation
import GossamerCore
import Metal
import QuartzCore
import Synchronization

extension Viewport
{
    struct State: @unchecked Sendable
    {
        var orbit: Orbit?
        var flight: Flight?
        var layer: CAMetalLayer?
        var isVisible = false
        /// Asks the engine to draw. Nil until there is a splat.
        var redraw: (@Sendable () -> Void)?
        var scene: PreviewScene?
        var isNewScene = false
        /// Whether someone chose the viewpoint, which then stays.
        var isTouched = false
        var showsCameras = true
        var selected: Int?
        /// Photos to draw in another color than the rest.
        var doubtful: Set<Int> = []
    }
}
