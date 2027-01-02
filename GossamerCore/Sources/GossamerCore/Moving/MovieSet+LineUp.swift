#if os(macOS) // Moving splats are only made on Macs.
    extension MovieSet
    {
        /// Only some of the movies, by their numbers
        func only(_ some: [Int]) throws -> MovieSet
        {
            try MovieSet(
                some.map { movies[$0] }, tracks: some.map { tracks[$0] }, starts: some.map { starts[$0] }, lengths: some.map { lengths[$0] },
                frameRates: some.map { frameRates[$0] }, frames: some.map { frames[$0] }, clocks: some.map { clocks[$0] },
                shared: some.map { shared[$0] }, codes: some.map { codes[$0] }, nudges: some.map { nudges[$0] })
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
                clocks: clocks, shared: shared, codes: codes, nudges: nudges)
        }
    }
#endif
