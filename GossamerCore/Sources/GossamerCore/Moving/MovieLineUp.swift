#if os(macOS) // Moving splats are only made on Macs.
    import Foundation

    /// Puts movies on one clock, each by the best that it has. Phones of one take stay as their shared clock says, and only what lacks a timecode
    /// to rely on goes by its sound.
    struct MovieLineUp
    {
        typealias Clock = MovieSet.Clock

        /// So many movies of a shared clock are enough to compare others with. With three, one that lost some of its sound is outvoted.
        private static let references = 3
        /// Seconds. Sound takes a few ms per meter.
        private static let tolerance = 0.05

        /// Seconds into each movie at which the last one starts
        let starts: [Double]
        /// What told for each
        let clocks: [Clock]
        /// Movies with the same number are from phones of one take, which agree on the time to a few ms.
        let shared: [Int]

        /// `wanted` leaves no choice, but movies without timecode can't go by it. `hear` reads the sound of one movie, which takes longest.
        init(_ tracks: [MovieTracks], by wanted: Clock?, hear: @Sendable (Int) throws -> [Float]) throws
        {
            shared = wanted == .sound || wanted == .firstFrames ? Array(tracks.indices) : Self.takes(tracks)
            guard wanted != .firstFrames else
            {
                starts = tracks.map { _ in 0 }
                clocks = tracks.map { _ in .firstFrames }
                return
            }
            let codes = tracks.map { wanted == .sound ? nil : $0.timecode }
            guard wanted != .timecode || codes.contains(where: { $0 != nil }) else
            {
                throw GossamerError.scene("None of these movies has a timecode that Gossamer can read")
            }
            let groups = Self.groups(wanted == .timecode ? codes.indices.map { codes[$0] == nil ? $0 : -1 } : shared, codes)
            let offsets = groups.map { group in group.map { i in codes[i].map { codes[group[0]]! - $0 } ?? 0 } }
            let stated = groups.map { codes[$0[0]].map { -$0 } }
            var found = [Double?](repeating: nil, count: groups.count)
            if groups.count == 1
            {
                found = [0]
            }
            else
            {
                found = try Self.compare(groups, offsets, hear)
            }
            let agreed = Self.trustTimecode(stated, &found)
            let lost = groups.indices.filter { found[$0] == nil }.flatMap { groups[$0] }.sorted()
            guard lost.isEmpty else
            {
                let names = lost.map { i in
                    tracks.count { $0.name == tracks[i].name } > 1 ? "\(tracks[i].folder)/\(tracks[i].name)" : tracks[i].name
                }
                throw Self.failure(names, of: tracks.count)
            }
            var starts = [Double](repeating: 0, count: tracks.count)
            var clocks = [Clock](repeating: .sound, count: tracks.count)
            for (g, group) in groups.enumerated()
            {
                for (i, offset) in zip(group, offsets[g])
                {
                    starts[i] = found[g]! + offset
                    clocks[i] = group.count > 1 || agreed.contains(g) ? .timecode : .sound
                }
            }
            let least = starts.min()!
            self.starts = starts.map { $0 - least }
            self.clocks = clocks
        }

        /// The number of the first movie with the same shared clock
        private static func takes(_ tracks: [MovieTracks]) -> [Int]
        {
            tracks.indices.map { i in
                guard let take = tracks[i].take, tracks[i].timecode != nil else
                {
                    return i
                }
                return tracks.firstIndex { $0.take == take && $0.timecode != nil }!
            }
        }

        /// Movies that don't move against each other. Those with timecode come first, and the largest of them.
        private static func groups(_ numbers: [Int], _ codes: [Double?]) -> [[Int]]
        {
            Dictionary(grouping: numbers.indices, by: { numbers[$0] }).values.sorted { a, b in
                let (first, second) = (codes[a[0]] != nil, codes[b[0]] != nil)
                return first != second ? first : a.count != b.count ? a.count > b.count : a[0] < b[0]
            }
        }

        /// When each group starts by its sound, or nil where that doesn't tell
        private static func compare(_ groups: [[Int]], _ offsets: [[Double]], _ hear: @Sendable (Int) throws -> [Float]) throws -> [Double?]
        {
            var recordings: [SoundAligner.Recording] = []
            for g in groups.indices
            {
                let some = groups[g].indices.prefix(references)
                let sounds = try concurrentMap(some.count) { try hear(groups[g][$0]) }
                recordings += some.map { .init(sound: sounds[$0], group: g, offset: offsets[g][$0]) }
            }
            return SoundAligner.align(recordings, groups: groups.count)
        }

        /// Timecode is exact if the cameras' clocks were set together, and far off if not. So groups that sound agrees with go by it, and so do those that can't
        /// be heard, unless clocks were found to differ. Returns which ones do.
        private static func trustTimecode(_ stated: [Double?], _ found: inout [Double?]) -> Set<Int>
        {
            let heard = stated.indices.filter { stated[$0] != nil && found[$0] != nil }
            func difference(_ g: Int) -> Double
            {
                stated[g]! - found[g]!
            }
            let sets = heard.map { g in heard.filter { abs(difference($0) - difference(g)) < tolerance } }
            guard let most = sets.map(\.count).max(), most > 1 || heard.count == 1 else
            {
                return []
            }
            let best = sets.first { $0.count == most }!
            let shift = best.reduce(0) { $0 + difference($1) } / Double(most)
            let silent = stated.indices.filter { stated[$0] != nil && found[$0] == nil }
            for g in best + silent
            {
                found[g] = stated[g]! - shift
            }
            return best.count + silent.count > 1 ? Set(best + silent) : []
        }

        private static func failure(_ names: [String], of count: Int) -> GossamerError
        {
            let which = names.count + 1 >= count ? "these movies" : names.joined(separator: ", ")
            return .scene("Gossamer couldn't synchronize \(which). \(names.count == 1 ? "It needs" : "They need") sound from the same moment, or matching timecode")
        }
    }
#endif
