import Foundation
import Metal

struct Penalties
{
    /// Weight of the summed splat extents.
    var scale: Float = 0
    /// Weight of the opacity entropy, which pushes splats toward fully opaque or fully transparent.
    var entropy: Float = 0
}
