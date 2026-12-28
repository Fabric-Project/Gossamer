import Foundation
import Testing

@testable import GossamerCapture
@testable import GossamerCore

struct SharedClockTests
{
    /// Two clocks that are far apart and drift, and messages that take 2 to 60 ms, mostly longer one way.
    @Test func findsTheOffsetOfADriftingClock() throws
    {
        var random = SeededRandom(state: 1)
        let apart: Int64 = 86_400_000_000_000
        let drift = 15e-6
        func main(_ local: Int64) -> Int64
        {
            local + apart + Int64(Double(local) * drift)
        }
        var clock = SharedClock()
        var now: Int64 = 1_000_000_000
        var worst: Int64 = 0
        #expect(clock.offset(at: now) == nil)
        for i in 0..<600
        {
            let there = Int64.random(in: 2_000_000...60_000_000, using: &random)
            let back = Int64.random(in: 2_000_000...20_000_000, using: &random)
            clock.add(
                .init(sent: now, received: main(now + there), replied: main(now + there) + 300_000, returned: now + there + 300_000 + back))
            now += 500_000_000
            guard i >= 20 else
            {
                continue
            }
            let (offset, error) = try #require(clock.offset(at: now))
            let off = abs(now + offset - main(now))
            #expect(off <= error + 1000, "wrong by \(off) ns, claimed \(error)")
            worst = max(worst, off)
        }
        #expect(worst < 4_000_000, "\(worst)")
    }

    /// The overlap of all ranges beats the quickest exchange.
    @Test func overlapIsSurerThanTheBestExchange() throws
    {
        var clock = SharedClock()
        clock.add(.init(sent: 0, received: 1_000_000, replied: 1_000_000, returned: 11_000_000)) // Slow answer
        clock.add(.init(sent: 11_000_000, received: 21_000_000, replied: 21_000_000, returned: 22_000_000)) // Slow question
        let (offset, error) = try #require(clock.offset(at: 22_000_000))
        #expect(abs(offset) < 10_000 && error < 1_010_000, "\(offset) \(error)")
    }

    @Test func startsOverWhenAClockJumps() throws
    {
        var clock = SharedClock()
        clock.add(.init(sent: 0, received: 1_000_000, replied: 1_000_000, returned: 2_000_000))
        clock.add(.init(sent: 5_000_000, received: 9_006_000_000, replied: 9_006_000_000, returned: 7_000_000))
        #expect(try #require(clock.offset(at: 7_000_000)).nanoseconds == 9_000_000_000)
    }
}
