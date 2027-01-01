import Foundation
import Testing

@testable import GossamerCore

@Suite struct StandCheckTests
{
    /// A view of a wall full of random squares, 4 pixels wide, from `shift` pixels to the right, with somebody `person` pixels from the left
    private func picture(shift: Int = 0, brighter: Float = 0, person: Int? = nil) -> StandCheck.Picture
    {
        let (width, height) = (320, 180)
        let values = (0..<width * height).map { i -> Float in
            let (x, y) = (i % width, i / width)
            if let person, x >= person, x < person + 90, y > 30
            {
                return Float((x - person) * 7 % 50 + y % 30)
            }
            var random = SplitMix(UInt64((x + shift) / 4) &* 7919 &+ UInt64(y / 4))
            return Float(random.next() % 200) + brighter
        }
        return StandCheck.Picture(width: width, height: height, values: values)
    }

    private struct SplitMix
    {
        var state: UInt64

        init(_ seed: UInt64)
        {
            state = seed
        }

        mutating func next() -> UInt64
        {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }

    @Test func standsWhoeverWalksPastAndHoweverBright()
    {
        let pictures = (0..<7).map { picture(shift: $0 % 2, brighter: Float($0) * 5, person: $0 * 35) }
        #expect(StandCheck.stood(pictures) == true)
    }

    @Test func slidingAndTurningCount()
    {
        #expect(StandCheck.stood((0..<7).map { picture(shift: $0 * 3) }) == false)
        #expect(StandCheck.stood((0..<7).map { picture(shift: $0 < 3 ? 0 : 12) }) == false)
    }

    /// A single picture that somebody hides, or that is broken, doesn't matter.
    @Test func onePictureMayDiffer()
    {
        #expect(StandCheck.stood((0..<7).map { picture(shift: $0 == 5 ? 100 : 0) }) == true)
    }

    @Test func emptyWallsDontTell()
    {
        let plain = StandCheck.Picture(width: 320, height: 180, values: [Float](repeating: 90, count: 320 * 180))
        #expect(StandCheck.stood([plain, plain, plain]) == nil)
        #expect(StandCheck.stood([picture()]) == nil)
    }
}
