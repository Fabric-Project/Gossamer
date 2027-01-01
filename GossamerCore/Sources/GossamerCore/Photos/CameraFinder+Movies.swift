#if os(macOS) // Moving splats are only made on Macs.
    import Foundation
    import simd

    extension CameraFinder
    {
        /// How often whoever moves is matched between movies
        private static let moments = 16

        /// In 9 sets of 4 cameras of one dance, all that were more than 4 px off had less than 1300 matches, and all others more than 1500.
        private static let enoughMatches = 1400

        /// Finds the cameras of movies of the same moment. They must stand still, and may be few and far apart. What they see without whoever
        /// moves holds them together. In the result, photos are movies.
        public func find(_ movies: MovieSet) throws -> Reconstruction
        {
            try find(movies, rooms: movies.emptyRooms(people: People(gpu: refiner.gpu), MovingGPU(gpu: refiner.gpu)))
        }

        /// `progress` runs from 0 to 1.
        func find(_ movies: MovieSet, rooms: [MovieSet.Room], _ progress: (Double) throws -> Void = { _ in }) throws -> Reconstruction
        {
            // Lenses of one phone are too close to each other to tell how far away anything is, which this goes by. So the others follow once the
            // first ones are found.
            let first = movies.movies.indices.filter { movies.tracks[$0] == nil }
            let others = movies.movies.indices.filter { movies.tracks[$0] != nil }
            var (found, placed) = try findFirst(movies, first, rooms: rooms, others, progress)
            let order = first + placed
            for i in found.shots.indices
            {
                found.shots[i].photo = order[found.shots[i].photo]
            }
            found.leftOut = found.leftOut.map { LeftOut(photo: order[$0.photo], reason: $0.reason) }
            found.leftOut += others.filter { !placed.contains($0) }.map { LeftOut(photo: $0, reason: .unclear) }
            return found
        }

        /// Goes by the first lens of each phone, then places the `others`. In the result, photos are the first ones, then those of the others that were
        /// `placed`.
        private func findFirst(
            _ all: MovieSet, _ first: [Int], rooms: [MovieSet.Room], _ others: [Int], _ progress: (Double) throws -> Void
        ) throws -> (found: Reconstruction, placed: [Int])
        {
            let movies = try all.only(first)
            guard movies.movies.count >= 3 else
            {
                throw GossamerError.scene("Gossamer needs at least 3 movies")
            }
            timings = []
            log = []
            let gpu = refiner.gpu
            let infos = first.map { rooms[$0].info }
            let photos = PhotoSet(infos, decoded: first.map { rooms[$0].photo }, processor: try ImageProcessor(gpu: gpu))
            let moments = try timed("moments") { try movies.moments(Self.moments, like: infos, device: gpu.device) }
            try progress(0.15)
            let candidates = try guessAll(photos, moments)
            var features = try timed("features") { try findFeatures(photos, moments) }
            try progress(0.4)
            let sizes = infos.indices.map { photos.size($0, longestSide: settings.matchingSize) }
            let starts = candidates.map { cameras in zip(cameras, sizes).map { $0.resized(width: $1.width, height: $1.height) } }
            let focals = zip(first, sizes).map { movie, size in
                toldLens(all, movie).map { Double($0.camera.resized(width: size.width, height: size.height).focal.x) }
            }
            var solver = try FixedCameraRefiner(starts, focals: focals, features: features, gpu: gpu)
            defer { log = [Self.describe(features)] + solver.log + log }
            var found = try timed("cameras") { try solver.refine { try progress(0.4 + 0.5 * $0) } }
            let placed = try timed("second lenses") { try placeOthers(all, others, first, rooms, &found, &features) }
            try progress(1)
            return (try reconstruction(found, features[0], (first + placed).map { rooms[$0].info }), placed)
        }

        /// Adds the other lenses of each phone to what was found, if the phone says where they are. Returns those that could be placed.
        private func placeOthers(
            _ movies: MovieSet, _ others: [Int], _ first: [Int], _ rooms: [MovieSet.Room], _ found: inout FixedCameraRefiner.Result,
            _ features: inout [[Features]]
        ) throws -> [Int]
        {
            let known = others.filter { toldLens(movies, $0)?.offset != nil }
            guard !known.isEmpty else
            {
                return []
            }
            let infos = known.map { rooms[$0].info }
            let photos = PhotoSet(infos, decoded: known.map { rooms[$0].photo }, processor: try ImageProcessor(gpu: refiner.gpu))
            let moments = try movies.only(known).moments(Self.moments, like: infos, device: refiner.gpu.device)
            let own = try findFeatures(photos, moments)
            let placer = FixedCameraRefiner.SecondLensPlacer(found, features: features)
            var placed: [Int] = []
            for (k, movie) in known.enumerated()
            {
                let size = photos.size(k, longestSide: settings.matchingSize)
                let told = toldLens(movies, movie)!
                let second = FixedCameraRefiner.SecondLens(
                    first: first.firstIndex { movies.movies[$0] == movies.movies[movie] }!, offset: told.offset!,
                    camera: told.camera.resized(width: size.width, height: size.height), features: own.map { $0[k] })
                guard let (camera, distortion, seen, note) = try placer.place(second) else
                {
                    log.append("\(infos[k].movieName): too little in common with the other lenses")
                    continue
                }
                log.append("\(infos[k].movieName): \(note)")
                found.add(camera, distortion, seen)
                for moment in features.indices
                {
                    features[moment].append(second.features[moment])
                }
                placed.append(movie)
            }
            return placed
        }

        /// How much one of a phone's lenses shows, and where it is, seen from the first one, as far as the phone says. The camera's place means nothing.
        private func toldLens(_ movies: MovieSet, _ movie: Int) -> (camera: Camera, offset: LensOffset?)?
        {
            guard let file = CaptureFile.known(movies.movies[movie]),
                let number = movies.tracks[movie].map({ file.videos.firstIndex(of: $0) }) ?? 0, number < file.info.lenses.count,
                let focal = file.info.lenses[number].focal
            else
            {
                return nil
            }
            let lens = file.info.lenses[number]
            let isTurned = file.quarterTurns % 2 == 1
            let (width, height) = isTurned ? (lens.height, lens.width) : (lens.width, lens.height)
            let camera = Camera(
                rotation: ([1, 0, 0], [0, 1, 0], [0, 0, 1]), translation: .zero, focal: isTurned ? [focal.y, focal.x] : focal,
                center: [Float(width) / 2, Float(height) / 2], width: width, height: height)
            return (camera, LensOffset(fromFirst: lens.fromFirst, quarterTurns: file.quarterTurns))
        }

        private func timed<Value>(_ part: String, _ body: () throws -> Value) rethrows -> Value
        {
            let start = Date()
            defer { add(part, Date().timeIntervalSince(start)) }
            return try body()
        }

        /// The network's guesses differ from moment to moment, and now and then one is far off. So it is asked about several.
        private func guessAll(_ photos: PhotoSet, _ moments: [[DecodedPhoto]]) throws -> [[Camera]]
        {
            _ = try guess(photos) { _ in }
            var candidates = [guesses.map(\.camera)]
            for moment in stride(from: 0, to: moments.count, by: 2).map({ moments[$0] })
            {
                _ = try guess(PhotoSet(photos.infos, decoded: moment, processor: photos.processor)) { _ in }
                candidates.append(guesses.map(\.camera))
            }
            return candidates
        }

        /// First of the empty room, then of whoever moves at each moment, which is where that differs from the empty room
        private func findFeatures(_ photos: PhotoSet, _ moments: [[DecodedPhoto]]) throws -> [[Features]]
        {
            let finder = try FeatureFinder(gpu: refiner.gpu)
            let contrast: Float = 0.0015 // An empty room has little noise, being the middle of many frames
            let empty = try images(photos)
            var features = [try finder.find(empty, limit: 16384, contrast: contrast, slanted: true)]
            for moment in moments
            {
                let images = try images(PhotoSet(photos.infos, decoded: moment, processor: photos.processor))
                features.append(
                    try finder.find(images, limit: 16384, contrast: contrast, slanted: true) { images[$0].differs(from: empty[$0], at: $1) }
                )
            }
            refiner.gpu.forget()
            return features
        }

        private func images(_ photos: PhotoSet) throws -> [PixelImage]
        {
            var images: [PixelImage] = []
            try photos.resized(Array(photos.infos.indices), longestSide: settings.matchingSize) { images += $0.map(\.image) }
            return images
        }

        private static func describe(_ features: [[Features]]) -> String
        {
            let still = features[0].map { "\($0.count)" }
            let moving = features[0].indices.map { i in "\(features.dropFirst().map { $0[i].count }.reduce(0, +))" }
            return "features: " + still.joined(separator: " ") + ", moving: " + moving.joined(separator: " ")
        }

        /// Upright, with points from what two or more cameras see of the empty room
        private func reconstruction(_ found: FixedCameraRefiner.Result, _ room: [Features], _ infos: [PhotoInfo]) throws -> Reconstruction
        {
            let tracks = try Self.tracks(found, room)
            guard tracks.count >= 20 else
            {
                throw GossamerError.scene("Gossamer couldn't work out where these cameras stood")
            }
            let seen = tracks.flatMap { track, position in track.observations.map { ($0, found.cameras[$0.photo], position) } }
            let errors = seen.map { CameraRefiner.error($1, $2, $0.position) }
            let depths = seen.map { simd_dot($1.rotation.2, $2) + $1.translation.z }
            let down = TurnGuide(Sensed.read(infos), found.cameras).down
            let level = Self.leveling(found.cameras, tracks.map(\.1), down: down)
            let scale = 5 / PoseComparison.median(depths)
            let place = Similarity(scale: scale, rotation: level.rotation, translation: level.translation * scale)
            let points = tracks.map { track, position in
                let color = track.observations.reduce(SIMD3<Float>.zero) { $0 + SIMD3<Float>($1.color) }
                return ColmapScene.Point(
                    position: place.applied(to: position), color: SIMD3<UInt8>(color / Float(track.observations.count)))
            }
            let gains = ColorMatch.gains(infos.count, tracks.map(\.0))
            let shots = infos.indices.map { i -> Reconstruction.Shot in
                let matches = zip(found.pairs, found.matches).filter { $0.0.0 == i || $0.0.1 == i }
                return .init(
                    photo: i, camera: place.applied(to: found.cameras[i]).resized(width: infos[i].width, height: infos[i].height),
                    distortion: found.distortions[i], gain: gains[i], support: matches.reduce(0) { $0 + $1.1.count })
            }
            return Reconstruction(
                shots: shots, points: points, leftOut: [], medianError: PoseComparison.median(errors), leastSupport: Self.enoughMatches)
        }

        /// Without distortion
        private static func tracks(_ found: FixedCameraRefiner.Result, _ room: [Features]) throws -> [(Track, SIMD3<Float>)]
        {
            let ideal = room.indices.map { i in
                let camera = found.cameras[i]
                let bend = found.distortions[i]
                return room[i].positions.map { bend.undo(($0 - camera.center) / camera.focal) * camera.focal + camera.center }
            }
            let still = found.matches.map { $0.filter { $0.moment == 0 }.map { FeatureMatcher.Match(a: $0.a, b: $0.b, angle: 0) } }
            return try CameraRefiner.triangulate(CameraRefiner.tracks(room, ideal, found.pairs, still), found.cameras, limit: 2)
                .compactMap { $0 }
        }
    }
#endif
