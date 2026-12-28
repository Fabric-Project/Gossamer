#if os(macOS) // Moving splats are only made on Macs.
    import AVFoundation
    import Metal
    import simd

    /// Movies of the same moment, from cameras that stand still.
    public struct MovieSet: Sendable
    {
        public let movies: [URL]
        /// Seconds into each movie at which the last of them starts.
        public let starts: [Double]
        /// Seconds that each movie lasts.
        public let lengths: [Double]
        /// Seconds that all movies show.
        public let length: Double
        public let frameRates: [Double]
        public let clock: Clock

        public init(_ movies: [URL]) throws
        {
            self.movies = movies
            let tracks = try concurrentMap(movies.count) { try MovieTracks(movies[$0]) }
            frameRates = tracks.map(\.frameRate)
            let heard = SoundAligner.align(tracks.map(\.sound))
            let codes = tracks.compactMap(\.timecode)
            let stated = codes.count == movies.count ? Self.fromLast(codes) : nil
            // Timecode is exact if the cameras' clocks were set together, and far off if not. Sound takes a few ms per meter.
            if let stated, heard.map({ zip($0, stated).allSatisfy { abs($0 - $1) < 0.05 } }) ?? true
            {
                starts = stated
                clock = .timecode
            }
            else if let heard
            {
                starts = heard
                clock = .sound
            }
            else
            {
                throw GossamerError.scene(
                    "Gossamer couldn't line up these movies in time. They need sound from the same moment, or matching timecode")
            }
            let length = zip(tracks, starts).map { $0.length - $1 }.min()!
            guard length > 0 else
            {
                throw GossamerError.scene("these movies don't show the same moment")
            }
            self.length = length
            lengths = tracks.map(\.length)
        }

        /// Turns the time of day at which each started into seconds until the last one did.
        private static func fromLast(_ times: [Double]) -> [Double]
        {
            let last = times.max()!
            return times.map { last - $0 }
        }

        // MARK: Frames

        /// The frame of each movie that shows a moment, in seconds since the last movie starts.
        public func stills(at seconds: Double) throws -> [PhotoInfo]
        {
            let sizes = try concurrentMap(movies.count) { i in
                let image = try Movie.frames(movies[i], [frameTime(i, seconds)], tolerance: .positiveInfinity)[0]
                return (image.width, image.height)
            }
            return movies.indices.map {
                PhotoInfo(movie: movies[$0], time: frameTime($0, seconds), width: sizes[$0].0, height: sizes[$0].1)
            }
        }

        /// The same movies at another moment.
        public func stills(at seconds: Double, like others: [PhotoInfo]) -> [PhotoInfo]
        {
            zip(movies.indices, others).map {
                PhotoInfo(movie: movies[$0], time: frameTime($0, seconds), width: $1.width, height: $1.height)
            }
        }

        /// The middle of a movie's nearest frame, so that rounding can't pick its neighbor
        func frameTime(_ movie: Int, _ seconds: Double) -> CMTime
        {
            CMTime(
                seconds: (((starts[movie] + seconds) * frameRates[movie]).rounded() + 0.5) / frameRates[movie], preferredTimescale: 600_000)
        }

        /// Per pixel, the middle one of frames spread over the whole movie, without those that show people there.
        func emptyRooms(frames count: Int = 40, people finder: People, _ gpu: MovingGPU) throws -> [Room]
        {
            let device = gpu.gpu.device
            // While people are looked for in one movie, the next is read.
            let reading = Ahead(movies.count) { i -> [(info: PhotoInfo, photo: DecodedPhoto)] in
                let url = movies[i]
                let step = (starts[i] + length) / Double(count)
                let times = (0..<count).map { CMTime(seconds: (Double($0) + 0.5) * step, preferredTimescale: 60000) }
                return try await Movie.read(url, times, tolerance: CMTime(seconds: step / 2, preferredTimescale: 60000)) { image in
                    let info = PhotoInfo(movie: url, time: times[0], width: image.width, height: image.height)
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
                try await Movie.read(movies[i], (0..<count).map { frameTime(i, (Double($0) + 0.5) * length / Double(count)) }) {
                    try DecodedPhoto($0, rooms[i], device: device)
                }.map(\.value)
            }
            let all = try movies.map { _ in try reading.next() }
            return (0..<count).map { k in all.map { $0[k] } }
        }
    }
#endif
