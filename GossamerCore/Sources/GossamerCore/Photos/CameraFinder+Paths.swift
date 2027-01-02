#if os(macOS) // Moving splats are only made on Macs.
    import AVFoundation
    import Foundation
    import simd

    extension CameraFinder
    {
        /// At most this many frames are placed by what they show, and so many of each movie come from outside the chosen part.
        private static let mostFrames = 240, framesAround = 12
        /// Every how many frames one is placed, if the phone tells how it moved in between
        private static let usualStep = 2
        /// So many frames tell where a phone is that stood still.
        private static let stillFrames = 4
        /// Seconds, and share of the time between placed frames, for `CameraPath.following`. Tried on a take of 3 phones in hands, one of which was held out:
        /// 0.4 s blurs what lens shift and shaking do, and lost 1 dB. Placing each frame instead of every second one won nothing.
        private static let reach = 0.05, reachShare = 0.6

        /// Finds where cameras were that moved while they filmed, at each frame of the chosen part. In the result, photos are movies, `paths` tells how each
        /// moved, and its shot is where it was in the middle.
        func findPaths(_ movies: MovieSet, at seconds: [Double], _ progress: @escaping (Double) throws -> Void = { _ in }) throws -> Reconstruction
        {
            let stills = try movies.stills(at: seconds[seconds.count / 2])
            let all = seconds.map { movies.stills(at: $0, like: stills) }
            let tracks = Self.tracks(all, seconds, movies.frameRates)
            let isStill = try Self.standing(movies)
            let moving = isStill.indices.filter { !isStill[$0] }
            let step = max(
                moving.allSatisfy { tracks[$0] != nil } ? Self.usualStep : 1,
                Int((Double(seconds.count * moving.count) / Double(Self.mostFrames)).rounded(.up)))
            let chosen = Array(Set(stride(from: 0, to: seconds.count, by: step)).union([seconds.count - 1])).sorted()
            let around = Self.momentsAround(movies, seconds)
            let moments = chosen.map { seconds[$0] } + around
            let grid = chosen.flatMap { all[$0] } + around.flatMap { movies.stills(at: $0, like: stills) }
            let slots = Self.slots(isStill, moments: moments.count)
            let infos = slots.map { grid[$0] }
            let photos = PhotoSet(infos, processor: try ImageProcessor(gpu: refiner.gpu))
            videos = slots.map { $0 % stills.count }
            defer { videos = nil }
            var found = Self.resized(
                try find(photos, guessing: { try progress(0.4 * $0) }, placing: { try progress(0.4 + 0.6 * $0) }))
            for i in found.shots.indices
            {
                found.shots[i].photo = slots[found.shots[i].photo]
            }
            return try paths(found, moments, used: chosen.count, stills, tracks, isStill)
        }

        /// Per movie, whether its camera stood still. If nothing tells, it may have moved.
        private static func standing(_ movies: MovieSet) throws -> [Bool]
        {
            let files = Array(Set(movies.movies))
            let moved = try concurrentMap(files.count) { i in
                MovieFacts.hasMoved(files[i], CaptureFile.known(files[i]), length: movies.lengths[movies.movies.firstIndex(of: files[i])!])
            }
            return movies.movies.map { moved[files.firstIndex(of: $0)!] == false }
        }

        /// Which frames are placed, as moment times the number of cameras plus the camera. All of a phone that moved, and a few of one that stood still,
        /// for more would only tell the same again.
        static func slots(_ isStill: [Bool], moments: Int) -> [Int]
        {
            let some = Set((0..<stillFrames).map { ($0 * 2 + 1) * moments / (2 * stillFrames) })
            return (0..<moments).flatMap { k in
                isStill.indices.filter { !isStill[$0] || some.contains(k) }.map { k * isStill.count + $0 }
            }
        }

        /// Moments spread over the rest of the movies. From more places, more of what stands still is known, and more exactly.
        private static func momentsAround(_ movies: MovieSet, _ seconds: [Double]) -> [Double]
        {
            (0..<framesAround).map { (Double($0) + 0.5) * movies.length / Double(framesAround) }.filter {
                $0 < seconds[0] - 0.1 || $0 > seconds[seconds.count - 1] + 0.1
            }
        }

        /// Per movie, how the phone says it moved, or nil if it doesn't or lost its way
        private static func tracks(_ frames: [[PhotoInfo]], _ seconds: [Double], _ rates: [Double]) -> [[CameraPath.Place]?]
        {
            frames[0].indices.map { movie in
                // Frames are asked for by their middle, but the phone's clock counts from when they begin.
                let half = CMTime(seconds: 0.5 / rates[movie], preferredTimescale: 600_000)
                let own = frames.map { $0[movie] }.map {
                    PhotoInfo(movie: $0.url, track: $0.track, time: $0.time! - half, width: $0.width, height: $0.height)
                }
                let poses = Sensed.read(own, poses: true).compactMap { $0?.pose }
                guard poses.count == frames.count, Set(poses.map(\.way)).count == 1 else
                {
                    return nil
                }
                return zip(seconds, poses).map { CameraPath.Place(seconds: $0, camera: $1.camera) }
            }
        }

        /// With most of what is seen 5 away, as in all moving splats
        private static func resized(_ found: Reconstruction) -> Reconstruction
        {
            let some = stride(from: 0, to: found.points.count, by: max(found.points.count / 500, 1)).map { found.points[$0].position }
            let depths = found.shots.flatMap { shot in
                some.compactMap { p -> Float? in
                    guard let at = shot.camera.project(p), at.x > 0, at.y > 0, at.x < Float(shot.camera.width), at.y < Float(shot.camera.height)
                    else
                    {
                        return nil
                    }
                    return simd_dot(shot.camera.rotation.2, p) + shot.camera.translation.z
                }
            }
            let place = Similarity(scale: 5 / PoseComparison.median(depths), rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), translation: .zero)
            var result = found
            for i in result.shots.indices
            {
                result.shots[i].camera = place.applied(to: found.shots[i].camera)
            }
            for i in result.points.indices
            {
                result.points[i].position = place.applied(to: found.points[i].position)
            }
            return result
        }

        private func paths(
            _ found: Reconstruction, _ moments: [Double], used: Int, _ stills: [PhotoInfo], _ tracks: [[CameraPath.Place]?], _ isStill: [Bool]
        ) throws -> Reconstruction
        {
            var result = found
            result.shots = []
            result.leftOut = []
            result.paths = []
            let count = stills.count
            for movie in 0..<count
            {
                let own = found.shots.filter { $0.photo % count == movie && (isStill[movie] || $0.photo / count < used) }
                let used = isStill[movie] ? min(Self.stillFrames, moments.count) : used
                guard own.count * 2 >= used else
                {
                    let name = stills[movie].movieName
                    if stills[movie].track != nil
                    { // The phone's first lens does without it.
                        log.append("\(name): left out, only \(own.count) of \(used) frames placed")
                        result.leftOut.append(LeftOut(photo: movie, reason: .unclear))
                        result.paths.append(CameraPath([]))
                        continue
                    }
                    throw GossamerError.scene("Gossamer couldn't work out how the camera of \(name) moved")
                }
                var shot = own[own.count / 2]
                shot.photo = movie
                shot.support = own.map(\.support).sorted()[own.count / 2]
                shot.camera.center = own.reduce(.zero) { $0 + $1.camera.center } / Float(own.count)
                var path = CameraPath(own.map { .init(seconds: moments[$0.photo / count], camera: $0.camera, usual: shot.camera, gain: $0.gain) })
                if isStill[movie]
                {
                    path = path.standing()
                    log.append("\(stills[movie].movieName): stood still, placed by \(own.count) frames")
                }
                else if let track = tracks[movie]
                {
                    let scale = path.scale(of: track)
                    log.append(Self.describe(path, track, scale, stills[movie].movieName))
                    path = path.following(track, scale: scale, reach: Self.reach(path))
                }
                result.shots.append(shot)
                result.paths.append(path)
            }
            return result
        }

        private static func reach(_ path: CameraPath) -> Double
        {
            let length = path.places[path.places.count - 1].seconds - path.places[0].seconds
            let step = length / Double(max(path.places.count - 1, 1))
            return max(reach, reachShare * step)
        }

        /// How well the phone's own account fits: each second place is told from its neighbors, and compared with where it was found.
        private static func describe(_ path: CameraPath, _ track: [CameraPath.Place], _ scale: Float, _ name: String) -> String
        {
            let places = path.places
            let kept = CameraPath(places.indices.filter { $0 % 2 == 0 }.map { places[$0] })
            let told = kept.following(track, scale: scale, reach: reach(kept))
            let tested = places.indices.filter { $0 % 2 == 1 && $0 + 1 < places.count }.map { places[$0] }
            guard !tested.isEmpty else
            {
                return "\(name): \(places.count) frames placed"
            }
            let turns = tested.map { abs((told.place(at: $0.seconds).turn * $0.turn.inverse).normalized.angle) }.map { min($0, 2 * .pi - $0) }
            let shifts = tested.map { simd_distance(told.place(at: $0.seconds).position, $0.position) }
            let way = zip(places, places.dropFirst()).reduce(Float(0)) { $0 + simd_distance($1.0.position, $1.1.position) }
            return String(
                format: "\(name): \(places.count) frames placed, moved %.2f in all, frames in between are off by about %.3f° and %.4f", way,
                PoseComparison.median(turns) * 180 / .pi, PoseComparison.median(shifts))
        }
    }
#endif
