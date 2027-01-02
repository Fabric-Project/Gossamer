#if os(macOS) // Moving splats are only made on Macs.
    import AVFoundation
    import Metal
    import simd

    /// Movies of the same moment
    public struct MovieSet: Sendable
    {
        /// A movie that was filmed with several lenses at once is here once for each.
        public let movies: [URL]
        /// Which of the movie's videos to use, or nil for the first
        public let tracks: [CMPersistentTrackID?]
        /// Seconds into each movie at which the last of them starts.
        public let starts: [Double]
        /// Seconds that each movie lasts.
        public let lengths: [Double]
        /// Seconds that all movies show.
        public let length: Double
        public let frameRates: [Double]
        /// When the frames of each movie begin
        let frames: [MovieFrames]
        /// What told when each one starts
        public let clocks: [Clock]
        /// Movies with the same number are from phones of one take, which agree on the time to a few ms.
        let shared: [Int]
        /// Where each movie starts, for those with timecode
        let codes: [MovieTimecode?]

        /// How many frames later than thought each one started, as someone said who looked
        public let nudges: [Int]

        /// Without a `clock`, timecode and sound tell when each one started. Phones that film with several lenses at once count as so many cameras, unless
        /// `usesAllLenses` is off.
        public init(_ movies: [URL], by clock: Clock? = nil, usesAllLenses: Bool = true) throws
        {
            let read = try concurrentMap(movies.count) { try MovieTracks(movies[$0]) }
            let found = try MovieLineUp(read, by: clock) { try MovieTracks.sound(movies[$0]) }
            let videos = movies.map { url -> [CMPersistentTrackID?] in
                [nil] + (usesAllLenses ? CaptureFile.known(url)?.videos.dropFirst().map { $0 } ?? [] : [])
            }
            let own = movies.indices.flatMap { i in videos[i].map { _ in i } }
            let tracks = videos.flatMap { $0 }
            let frames = try concurrentMap(own.count) { i in
                MovieFrames(movies[own[i]], track: tracks[i], length: read[own[i]].length, frameRate: read[own[i]].frameRate)
            }
            try self.init(
                own.map { movies[$0] }, tracks: tracks, starts: own.map { found.starts[$0] }, lengths: own.map { read[$0].length },
                frameRates: own.map { read[$0].frameRate }, frames: frames, clocks: own.map { found.clocks[$0] }, shared: own.map { found.shared[$0] },
                codes: own.map { read[$0].code }, nudges: own.map { _ in 0 })
        }

        init(
            _ movies: [URL], tracks: [CMPersistentTrackID?], starts: [Double], lengths: [Double], frameRates: [Double], frames: [MovieFrames],
            clocks: [Clock], shared: [Int], codes: [MovieTimecode?], nudges: [Int]
        ) throws
        {
            let length = zip(lengths, starts).map { $0 - $1 }.min()!
            guard length > 0 else
            {
                throw GossamerError.scene("these movies don't show the same moment")
            }
            self.movies = movies
            self.tracks = tracks
            self.starts = starts
            self.lengths = lengths
            self.length = length
            self.frameRates = frameRates
            self.frames = frames
            self.clocks = clocks
            self.shared = shared
            self.codes = codes
            self.nudges = nudges
        }

        /// How many files there are, for some may have been filmed with several lenses
        public var fileCount: Int { Set(movies).count }

        /// Whether all are from phones of one take
        var sharesClock: Bool { fileCount > 1 && Set(shared).count == 1 }

        /// What told when most of them start
        public var clock: Clock
        {
            guard clocks[0] != .firstFrames else
            {
                return .firstFrames
            }
            return movies(by: .timecode).count >= movies(by: .sound).count ? .timecode : .sound
        }

        /// The movies whose start that clock told
        public func movies(by clock: Clock) -> [URL]
        {
            movies.indices.filter { clocks[$0] == clock && movies.firstIndex(of: movies[$0]) == $0 }.map { movies[$0] }
        }

        /// That of the moment at which the last movie starts. If the cameras' clocks differ, by that of the first.
        public var timecode: MovieTimecode?
        {
            movies.indices.lazy.compactMap { codes[$0]?.later(by: starts[$0]) }.first
        }

        /// Only the video that is used, to show frames of it
        public func asset(_ movie: Int) async throws -> AVAsset
        {
            try await Movie.asset(movies[movie], tracks[movie])
        }

        // MARK: Frames

        /// The frame of each movie that shows a moment, in seconds since the last movie starts.
        public func stills(at seconds: Double) throws -> [PhotoInfo]
        {
            let sizes = try concurrentMap(movies.count) { i in
                let image = try Movie.frames(movies[i], track: tracks[i], [frameTime(i, seconds)], tolerance: .positiveInfinity)[0]
                return (image.width, image.height)
            }
            return movies.indices.map {
                PhotoInfo(movie: movies[$0], track: tracks[$0], time: frameTime($0, seconds), width: sizes[$0].0, height: sizes[$0].1)
            }
        }

        /// The same movies at another moment.
        public func stills(at seconds: Double, like others: [PhotoInfo]) -> [PhotoInfo]
        {
            zip(movies.indices, others).map {
                PhotoInfo(movie: movies[$0], track: tracks[$0], time: frameTime($0, seconds), width: $1.width, height: $1.height)
            }
        }

        /// The middle of the frame of a movie that shows a moment
        func frameTime(_ movie: Int, _ seconds: Double) -> CMTime
        {
            CMTime(seconds: frames[movie].middle(closestTo: starts[movie] + together(seconds)), preferredTimescale: 600_000)
        }

        /// The time within half a frame of a moment at which the cameras' frames begin closest together, for their shutters aren't in step. What is asked for
        /// one frame after the other stays in order.
        private func together(_ seconds: Double) -> Double
        {
            let reach = frames.map(\.interval).max()! / 2
            let times = frames.indices.map { frames[$0].start(closestTo: starts[$0] + seconds) - starts[$0] }.filter { abs($0 - seconds) <= reach }
            let spreads = times.map { time in
                let begins = frames.indices.map { frames[$0].start(closestTo: starts[$0] + time) - starts[$0] }
                return begins.max()! - begins.min()!
            }
            // Equal ones differ by rounding, and then the same camera should tell each time.
            guard let least = spreads.min(), let best = spreads.firstIndex(where: { $0 < least + 1e-5 }) else
            {
                return seconds
            }
            return times[best]
        }

        /// Per pixel, the middle one of frames spread over the whole movie, without those that show people there.
        func emptyRooms(frames count: Int = 40, people finder: People, _ gpu: MovingGPU) throws -> [Room]
        {
            let device = gpu.gpu.device
            // While people are looked for in one movie, the next is read.
            let reading = Ahead(movies.count) { i -> [(info: PhotoInfo, photo: DecodedPhoto)] in
                let url = movies[i]
                let track = tracks[i]
                let step = (starts[i] + length) / Double(count)
                let times = (0..<count).map { CMTime(seconds: (Double($0) + 0.5) * step, preferredTimescale: 60000) }
                return try await Movie.read(url, track: track, times, tolerance: CMTime(seconds: step / 2, preferredTimescale: 60000)) { image in
                    let info = PhotoInfo(movie: url, track: track, time: times[0], width: image.width, height: image.height)
                    return (info, try DecodedPhoto(image, info, device: device))
                }.map(\.value)
            }
            return try movies.indices.map { _ in
                try autoreleasepool {
                    let read = try reading.next()
                    let (info, first) = read[0]
                    let photos = read.map(\.photo)
                    guard photos.allSatisfy({ $0.pixels.length == first.pixels.length }) else
                    {
                        throw GossamerError.scene("\(info.url.lastPathComponent) changes its size")
                    }
                    let people = try finder.masks(photos.map { ($0.pixels, $0.width, $0.height) })
                    let room = try gpu.room(photos.map(\.pixels), people: people)
                    return Room(
                        info: info, photo: DecodedPhoto(pixels: room.pixels, width: info.width, height: info.height, space: first.space),
                        hidden: room.hidden, hasPeople: people.count { $0 != nil } * 2 > people.count)
                }
            }
        }

        /// What all cameras saw at `count` moments, spread evenly.
        func moments(_ count: Int, like rooms: [PhotoInfo], device: MTLDevice) throws -> [[DecodedPhoto]]
        {
            let reading = Ahead(movies.count, ahead: movies.count) { i in
                try await Movie.read(movies[i], track: tracks[i], (0..<count).map { frameTime(i, (Double($0) + 0.5) * length / Double(count)) }) {
                    try DecodedPhoto($0, rooms[i], device: device)
                }.map(\.value)
            }
            let all = try movies.map { _ in try reading.next() }
            return (0..<count).map { k in all.map { $0[k] } }
        }
    }
#endif
