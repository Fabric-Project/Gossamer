import Foundation

/// Nanoseconds since the phone was switched on, not counting sleep. Cameras, microphone and motion sensors use the same clock.
public func hostNanoseconds() -> Int64
{
    Int64(clock_gettime_nsec_np(CLOCK_UPTIME_RAW))
}

/// What this phone knows about the main phone's clock.
///
/// Every exchange says that the truth lies within its error of its offset, and that range widens as clocks drift apart. The truth is where all
/// ranges overlap, which is never less sure than the quickest exchange alone.
public struct SharedClock: Sendable
{
    /// How far two phones' clocks may drift apart, as a share. Quartz is good to 20 ppm or so.
    static let drift = 40e-6
    private static let memory = 64

    private var ranges: [(at: Int64, low: Int64, high: Int64)] = []

    public init() {}

    public mutating func add(_ e: ClockExchange)
    {
        guard e.returned >= e.sent, e.replied >= e.received else
        {
            return
        }
        let new = (at: e.returned, low: e.offset - e.error, high: e.offset + e.error)
        if let now = range(at: e.returned), new.low > now.high || new.high < now.low
        {
            ranges = []
        } // One of the clocks jumped: a phone was restarted
        ranges.append(new)
        guard ranges.count > Self.memory else
        {
            return
        }
        // The one that says least by now
        ranges.remove(at: ranges.indices.max { width($0, at: e.returned) < width($1, at: e.returned) }!)
    }

    private func slack(_ at: Int64, _ now: Int64) -> Int64
    {
        Int64(Double(abs(now - at)) * Self.drift)
    }
    private func width(_ i: Int, at now: Int64) -> Int64
    {
        ranges[i].high - ranges[i].low + 2 * slack(ranges[i].at, now)
    }

    private func range(at now: Int64) -> (low: Int64, high: Int64)?
    {
        guard !ranges.isEmpty else
        {
            return nil
        }
        let low = ranges.map { $0.low - slack($0.at, now) }.max()!
        let high = ranges.map { $0.high + slack($0.at, now) }.min()!
        return low <= high ? (low, high) : ((low + high) / 2, (low + high) / 2)
    }

    /// What to add to this phone's clock at `now` to get the main one's, and by how much that may be wrong. Nil until there was an exchange.
    public func offset(at now: Int64) -> (nanoseconds: Int64, error: Int64)?
    {
        range(at: now).map { (($0.low + $0.high) / 2, ($0.high - $0.low) / 2) }
    }

    public var count: Int { ranges.count }
}
