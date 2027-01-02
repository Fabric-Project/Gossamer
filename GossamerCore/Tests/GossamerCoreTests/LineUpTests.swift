#if os(macOS)
    import CoreMedia
    import Foundation
    import Testing

    @testable import GossamerCore

    /// Which clock tells when each movie starts
    struct LineUpTests
    {
        /// A movie whose sound starts `heard` seconds into the same noise, and whose timecode says `code`
        private struct Phone
        {
            var heard: Double = 0, code: Double? = 0, take: UUID?
            var isSilent = false
        }

        /// What was listened to, in no order
        private final class Listener: @unchecked Sendable
        {
            private let lock = NSLock()
            private(set) var movies: Set<Int> = []

            func note(_ movie: Int)
            {
                lock.withLock { _ = movies.insert(movie) }
            }
        }

        private static func lineUp(_ phones: [Phone], by clock: MovieSet.Clock? = nil, isNamedAlike: Bool = false) throws -> (found: MovieLineUp, heard: Set<Int>)
        {
            var random = SeededGenerator(state: 1)
            let noise = (0..<32000).map { _ in Float.random(in: -1...1, using: &random) }
            let tracks = phones.enumerated().map { i, phone in
                MovieTracks(
                    length: 3, frameRate: 30,
                    code: phone.code.flatMap {
                        MovieTimecode(start: 3600 + $0, frameDuration: CMTime(value: 1, timescale: 240), isDrop: false, videoRate: 30)
                    }, take: phone.take, name: isNamedAlike ? "clip.mov" : "\(i).mov", folder: "Camera \(i)")
            }
            let listener = Listener()
            let found = try MovieLineUp(tracks, by: clock) { i in
                listener.note(i)
                return phones[i].isSilent ? [] : Array(noise.dropFirst(Int(phones[i].heard * 8000)).prefix(24000))
            }
            return (found, listener.movies)
        }

        private static func isClose(_ starts: [Double], _ wanted: [Double], within: Double = 0.001) -> Bool
        {
            zip(starts, wanted).allSatisfy { abs($0 - $1) < within }
        }

        @Test func phonesOfOneTakeTrustTheirSharedClock() throws
        {
            let take = UUID()
            let (found, heard) = try Self.lineUp([Phone(take: take), Phone(heard: 0.16, take: take)])
            #expect(found.clocks == [.timecode, .timecode] && found.starts == [0, 0] && found.shared == [0, 0] && heard.isEmpty)
        }

        @Test func soundStillWinsForTheSameTakeIfWanted() throws
        {
            let take = UUID()
            let (found, _) = try Self.lineUp([Phone(take: take), Phone(heard: 0.16, take: take)], by: .sound)
            #expect(found.clocks == [.sound, .sound] && Self.isClose(found.starts, [0.16, 0]))
        }

        @Test func soundCorrectsClocksThatWereNeverSet() throws
        {
            for takes in [[nil, nil], [UUID(), UUID()], [UUID(), nil]] as [[UUID?]]
            {
                let (found, _) = try Self.lineUp([Phone(take: takes[0]), Phone(heard: 0.16, take: takes[1])])
                #expect(found.clocks == [.sound, .sound] && Self.isClose(found.starts, [0.16, 0]))
            }
        }

        /// The third lost 160 ms of its sound, which must move neither it nor the camera without timecode.
        @Test func oneWithoutTimecodeLeavesTheOthersOnTheirClock() throws
        {
            let take = UUID()
            let codes = [0, 0.01, 0.02, 0.03, 0.04]
            var phones = codes.map { Phone(heard: $0, code: $0, take: take) }
            phones[2].heard += 0.16
            let (found, heard) = try Self.lineUp(phones + [Phone(heard: 0.5, code: nil)])
            #expect(found.clocks == [.timecode, .timecode, .timecode, .timecode, .timecode, .sound])
            #expect(Self.isClose(found.starts, [0.5, 0.49, 0.48, 0.47, 0.46, 0]) && found.shared == [0, 0, 0, 0, 0, 5])
            #expect(heard == [0, 1, 2, 5])
        }

        /// Sound that is 20 ms late, from far away, confirms timecode but doesn't replace it.
        @Test func onlyTheOneWithAWrongClockGoesBySound() throws
        {
            let (found, _) = try Self.lineUp([Phone(), Phone(heard: 0.12, code: 0.1), Phone(heard: 0.3, code: 7)])
            #expect(found.clocks == [.timecode, .timecode, .sound])
            #expect(abs(found.starts[0] - found.starts[1] - 0.1) < 1e-6 && abs(found.starts[1] - 0.19) < 0.002 && found.starts[2] == 0)
        }

        @Test func wantedTimecodeIsNotDoubted() throws
        {
            let (found, heard) = try Self.lineUp([Phone(), Phone(heard: 0.16, code: 1)], by: .timecode)
            #expect(found.clocks == [.timecode, .timecode] && found.starts == [1, 0] && heard.isEmpty)
            let (mixed, _) = try Self.lineUp([Phone(), Phone(heard: 1, code: 1), Phone(heard: 0.5, code: nil)], by: .timecode)
            #expect(mixed.clocks == [.timecode, .timecode, .sound] && Self.isClose(mixed.starts, [1, 0, 0.5]))
        }

        @Test func aSilentMovieGoesByItsTimecode() throws
        {
            let (found, _) = try Self.lineUp([Phone(), Phone(heard: 0.1, code: 0.1), Phone(code: 0.3, isSilent: true)])
            #expect(found.clocks == [.timecode, .timecode, .timecode] && Self.isClose(found.starts, [0.3, 0.2, 0]))
            let (silent, _) = try Self.lineUp([Phone(isSilent: true), Phone(code: 0.3, isSilent: true)])
            #expect(silent.clocks == [.timecode, .timecode] && Self.isClose(silent.starts, [0.3, 0]))
        }

        @Test func saysWhichMovieCannotBeLinedUp() throws
        {
            let error = #expect(throws: GossamerError.self) {
                try Self.lineUp([Phone(), Phone(heard: 0.1, code: 0.1), Phone(heard: 0.2, code: nil), Phone(code: nil, isSilent: true)])
            }
            #expect(error?.localizedDescription.contains("3.mov") == true && error?.localizedDescription.contains("0.mov") == false)
            let alike = #expect(throws: GossamerError.self) {
                try Self.lineUp([Phone(), Phone(heard: 0.1, code: 0.1), Phone(heard: 0.2, code: nil), Phone(code: nil, isSilent: true)], isNamedAlike: true)
            }
            #expect(alike?.localizedDescription.contains("Camera 3/clip.mov") == true)
        }
    }
#endif
