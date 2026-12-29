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
            // Lenses of one phone are too close to each other to tell how far away anything is, which this goes by.
            let first = movies.movies.indices.filter { movies.tracks[$0] == nil }
            var found = try findFirst(movies.only(first), rooms: first.map { rooms[$0] }, progress)
            for i in found.shots.indices
            {
                found.shots[i].photo = first[found.shots[i].photo]
            }
            found.leftOut = found.leftOut.map { LeftOut(photo: first[$0.photo], reason: $0.reason) }
            found.leftOut += movies.movies.indices.filter { movies.tracks[$0] != nil }.map { LeftOut(photo: $0, reason: .unclear) }
            return found
        }

        /// The same, if each movie was filmed with one lens
        private func findFirst(_ movies: MovieSet, rooms: [MovieSet.Room], _ progress: (Double) throws -> Void) throws -> Reconstruction
        {
            guard movies.movies.count >= 3 else
            {
                throw GossamerError.scene("Gossamer needs at least 3 movies")
            }
            timings = []
            log = []
            let gpu = refiner.gpu
            let infos = rooms.map(\.info)
            let photos = PhotoSet(infos, decoded: rooms.map(\.photo), processor: try ImageProcessor(gpu: gpu))
            let moments = try timed("moments") { try movies.moments(Self.moments, like: infos, device: gpu.device) }
            try progress(0.15)
            let candidates = try guessAll(photos, moments)
            let features = try timed("features") { try findFeatures(photos, moments) }
            try progress(0.4)
            let sizes = infos.indices.map { photos.size($0, longestSide: settings.matchingSize) }
            let starts = candidates.map { cameras in zip(cameras, sizes).map { $0.resized(width: $1.width, height: $1.height) } }
            var solver = try FixedCameraRefiner(starts, features: features, gpu: gpu)
            defer { log = [Self.describe(features)] + solver.log }
            let found = try timed("cameras") { try solver.refine { try progress(0.4 + 0.6 * $0) } }
            return try reconstruction(found, features[0], infos)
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
