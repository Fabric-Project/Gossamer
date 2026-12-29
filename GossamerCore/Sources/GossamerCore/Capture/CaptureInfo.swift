import CoreMedia
import Foundation
import simd

/// What a movie made by Gossamer Capture says about itself. See docs/CAPTURE.md for what else is in the file.
public struct CaptureInfo: Codable, Sendable, Equatable
{
    public var version = 1
    /// The same for all phones that recorded it together
    public var take: UUID
    public var phone: UUID
    public var phoneName, model: String
    public var isMain: Bool
    /// What the clock that all phones share said at second 0 of the movie, in nanoseconds, and by how much that may be wrong
    public var start, clockError: Int64
    /// The same moment by the main phone's calendar
    public var date: Date
    public var lenses: [Lens]
    /// Whether the phone called LiDAR's depth absolute, which means meters, and not relative. Nil if there is none, or it didn't tell.
    public var depthIsAbsolute: Bool?
    /// The session that the phones joined, and which take of it this is, from 1 on. Nil for a phone on its own.
    public var session: String?
    public var takeNumber: Int?

    public init(
        take: UUID, phone: UUID, phoneName: String, model: String, isMain: Bool, start: Int64, clockError: Int64, date: Date, lenses: [Lens]
    )
    {
        self.take = take
        self.phone = phone
        self.phoneName = phoneName
        self.model = model
        self.isMain = isMain
        self.start = start
        self.clockError = clockError
        self.date = date
        self.lenses = lenses
    }
}
