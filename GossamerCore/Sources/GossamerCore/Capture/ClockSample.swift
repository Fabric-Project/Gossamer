import CoreMedia
import Foundation
import simd

/// What the clock that all phones share said at some time of a movie.
public struct ClockSample: Codable, Sendable, Equatable
{
    /// Seconds into the movie
    public var time: Double
    /// In nanoseconds, and by how much that may be wrong
    public var shared, error: Int64

    public init(time: Double, shared: Int64, error: Int64)
    {
        self.time = time
        self.shared = shared
        self.error = error
    }
}
