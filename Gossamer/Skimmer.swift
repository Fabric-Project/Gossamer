import AVFoundation
import GossamerCore
import SwiftUI

/// Where the pointer is over the movies. On its own, as it changes all the time.
@MainActor @Observable final class Skimmer
{
    /// Which movie the pointer is on, and the moment in seconds since the last movie starts. Nil when it is elsewhere.
    var place: (movie: Int, moment: Double, x: Double)?
}
