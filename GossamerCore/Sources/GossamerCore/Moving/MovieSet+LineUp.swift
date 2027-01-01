#if os(macOS) // Moving splats are only made on Macs.
    extension MovieSet
    {
        /// Seconds into each movie at which the last one starts, and what told. `wanted` leaves no choice.
        static func lineUp(_ tracks: [MovieTracks], by wanted: Clock?) throws -> (starts: [Double], clock: Clock)
        {
            if wanted == .firstFrames
            {
                return (tracks.map { _ in 0 }, .firstFrames)
            }
            // Phones of one take share a clock, good to a few ms. Sound can't correct it: older phones lose some, and what follows moves up.
            let sharesClock = tracks[0].take != nil && tracks.allSatisfy { $0.take == tracks[0].take && $0.timecode != nil }
            let heard = wanted == .timecode || (wanted == nil && sharesClock) ? nil : SoundAligner.align(tracks.map(\.sound))
            let codes = wanted == .sound ? [] : tracks.compactMap(\.timecode)
            let stated = codes.count == tracks.count ? fromLast(codes) : nil
            // Timecode of other cameras is exact if their clocks were set together, and far off if not. Sound takes a few ms per meter.
            if let stated, heard.map({ zip($0, stated).allSatisfy { abs($0 - $1) < 0.05 } }) ?? true
            {
                return (stated, .timecode)
            }
            guard let heard else
            {
                throw GossamerError.scene(
                    "Gossamer couldn't synchronize these movies. They need sound from the same moment, or matching timecode")
            }
            return (heard, .sound)
        }

        /// Only some of the movies, by their numbers
        func only(_ some: [Int]) throws -> MovieSet
        {
            try MovieSet(
                some.map { movies[$0] }, tracks: some.map { tracks[$0] }, starts: some.map { starts[$0] }, lengths: some.map { lengths[$0] },
                frameRates: some.map { frameRates[$0] }, frames: some.map { frames[$0] }, clock: clock, codes: some.map { codes[$0] },
                nudges: some.map { nudges[$0] })
        }

        /// Turns the time of day at which each started into seconds until the last one did.
        private static func fromLast(_ times: [Double]) -> [Double]
        {
            let last = times.max()!
            return times.map { last - $0 }
        }

        /// The same movies, but one of them started `frames` of its frames later than thought, with all its lenses. Nil if they then show nothing in common.
        public func nudging(_ movie: Int, by frames: Int) -> MovieSet?
        {
            var starts = starts
            var nudges = nudges
            for i in movies.indices where movies[i] == movies[movie]
            {
                starts[i] -= Double(frames) / frameRates[i]
                nudges[i] += frames
            }
            let least = starts.min()!
            return try? MovieSet(
                movies, tracks: tracks, starts: starts.map { $0 - least }, lengths: lengths, frameRates: frameRates, frames: self.frames,
                clock: clock, codes: codes, nudges: nudges)
        }
    }
#endif
