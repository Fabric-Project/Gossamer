import Foundation
import Metal

struct Penalties
{
    /// Weight of the summed splat extents.
    var scale: Float = 0
    /// Weight of the opacity entropy, which pushes splats toward fully opaque or fully transparent.
    var entropy: Float = 0
    /// Multiplies the opacity of a still splat for every view that sees it, after the update.
    var fade: Float = 1
}
