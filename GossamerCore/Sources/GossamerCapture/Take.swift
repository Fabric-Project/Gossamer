import Foundation

/// A recording that all phones make together, by the main phone's clock.
public struct Take: Codable, Sendable, Equatable
{
    public var id: UUID
    /// In nanoseconds of the main phone's clock. `stop` is nil until someone presses the button.
    public var start: Int64
    public var stop: Int64?
    /// `start` by the main phone's calendar
    public var date: Date
    /// Nil for a phone on its own
    public var label: Label?

    public init(id: UUID = UUID(), start: Int64, stop: Int64? = nil, date: Date, label: Label? = nil)
    {
        self.id = id
        self.start = start
        self.stop = stop
        self.date = date
        self.label = label
    }
}
