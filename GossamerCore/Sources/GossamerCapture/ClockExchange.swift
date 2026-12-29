import Foundation

/// One question to the main phone about its time, and the answer (Cristian's algorithm).
public struct ClockExchange: Sendable, Equatable
{
    /// By this phone's clock: when it asked, and when the answer came
    public var sent, returned: Int64
    /// By the main phone's clock: when the question came, and when it answered
    public var received, replied: Int64

    public init(sent: Int64, received: Int64, replied: Int64, returned: Int64)
    {
        self.sent = sent
        self.received = received
        self.replied = replied
        self.returned = returned
    }

    /// What to add to this phone's clock to get the main one's, if both ways took equally long
    public var offset: Int64 { ((received - sent) + (replied - returned)) / 2 }
    /// The most that can be wrong, if one way took no time at all
    public var error: Int64 { max((returned - sent) - (replied - received), 0) / 2 }
}
