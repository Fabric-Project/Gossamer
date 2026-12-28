import Accelerate
import Foundation
import simd

/// One point of the scene as seen in several photos.
struct Track: Sendable
{
    var observations: [Observation]
}
