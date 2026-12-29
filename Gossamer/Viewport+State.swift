import Foundation
import GossamerCore
import Metal
import QuartzCore
import Synchronization

@available(iOS 18, *) extension Viewport
{
    struct State: @unchecked Sendable
    {
        var playback: Playback?
        var orbit: Orbit?
        var flight: Flight?
        var layer: CAMetalLayer?
        /// In pixels, around the part of the layer that nothing covers
        var margins = Margins()
        var isVisible = false
        /// Asks the engine to draw. Nil until there is a splat.
        var redraw: (@Sendable () -> Void)?
        var scene: PreviewScene?
        /// What the phone recorded. What LiDAR saw is shown until there is a splat.
        var recorded: PreviewScene?
        var isNewScene = false
        /// Whether someone chose the viewpoint, which then stays.
        var isTouched = false
        var showsCameras = true
        var selected: Int?
        /// Photos to draw in another color than the rest.
        var doubtful: Set<Int> = []
    }
}
