#if os(macOS) // Moving splats are only made on Macs.
    import AVFoundation
    import simd

    extension MoviePreparation
    {
        /// Finds out how far away the room is, and everything at each moment. Returns points in the room.
        func measureDepth() throws -> [ColmapScene.Point]
        {
            let views = try (0..<used).map { i in
                (picture: try corrected(i, [rooms[shots[i].photo].photo], inputs[i])[0], camera: camera(i, inputs[i]))
            }
            var maps = try depth(views)
            let scale = DepthMap.fit(&maps, to: matched.map(\.position))
            log.append(String(format: "depth of the room times %.3f to match the points", scale))
            let captures = try findCaptures()
            let measured = try measureRoom(captures)
            let lidar = measured.isEmpty ? nil : try Lidar(measured, points: matched.map(\.position))
            ground(&maps, lidar, foundAny: !measured.isEmpty)
            let points = DepthMap.thinned(maps.indices.flatMap { i in maps[i].points(views[i].picture, isHidden: isHidden(i)) })
            log.append("points in the room: \(matched.count) matched, \(points.count) from depth")
            try groundFrames(maps, captures, measured, lidar)
            return points
        }

        /// The network knows shapes, and LiDAR how far away they are.
        func findCaptures() throws -> [CaptureFile?]
        {
            guard settings.usesLidar else
            {
                return []
            }
            // LiDAR sits next to the first lens, and matches only its pictures.
            let urls = (0..<used).map { movies.tracks[shots[$0].photo] == nil ? movies.movies[shots[$0].photo] : nil }
            return try concurrentMap(used) { i in
                try urls[i].flatMap { CaptureFile($0) }.flatMap { $0.depth == nil ? nil : $0 }
            }
        }

        /// What LiDAR says about the room, from pictures all over the movie
        private func measureRoom(_ captures: [CaptureFile?]) throws -> [Int: DepthMap]
        {
            let (movies, shots, ideal) = (movies, shots, ideal)
            let maps = try concurrentMap(captures.count) { i -> DepthMap? in
                let start = movies.starts[shots[i].photo]
                let times = (0..<20).map { CMTime(seconds: start + (Double($0) + 0.5) * movies.length / 20, preferredTimescale: 60000) }
                guard let capture = captures[i], let still = Lidar.still(try capture.depths(at: times).compactMap { $0 }) else
                {
                    return nil
                }
                return Lidar.map(still, shots[i], ideal: ideal[i])
            }
            return Dictionary(uniqueKeysWithValues: maps.enumerated().compactMap { i, map in map.map { (i, $0) } })
        }

        private func ground(_ maps: inout [DepthMap], _ lidar: Lidar?, foundAny: Bool)
        {
            guard let lidar else
            {
                if foundAny
                {
                    log.append("LiDAR left out, for it doesn't fit the points")
                }
                return
            }
            for (i, map) in lidar.maps
            {
                let hidden = isHidden(i)
                maps[i].ground(on: map) { !hidden($0) }
            }
            let text = "LiDAR of \(lidar.maps.count) cameras, %.3f units per meter, \(lidar.contradicting) left out"
            log.append(String(format: text, lidar.scale))
        }

        /// Where nobody ever saw the room, from 0 to 1 across and down
        private func isHidden(_ i: Int) -> @Sendable (SIMD2<Float>) -> Bool
        {
            let (own, bend, ideal) = (shots[i].camera, shots[i].distortion, ideal[i])
            let room = rooms[shots[i].photo]
            let size = SIMD2(Float(ideal.width), Float(ideal.height))
            return { at in
                let place = bend.apply((at * size - ideal.center) / ideal.focal) * own.focal + own.center
                guard place.x >= 0, place.y >= 0, place.x < Float(own.width), place.y < Float(own.height) else
                {
                    return false
                }
                return room.hidden[Int(place.y) * own.width + Int(place.x)] == 1
            }
        }

        private func groundFrames(_ roomMaps: [DepthMap], _ captures: [CaptureFile?], _ measured: [Int: DepthMap], _ lidar: Lidar?) throws
        {
            let times = frameTimes
            let pictures = try concurrentMap(captures.count) { i -> [DepthPicture?] in
                guard lidar?.maps[i] != nil else
                {
                    return []
                }
                return try captures[i]!.depths(at: times.map { CMTime(seconds: $0[i], preferredTimescale: 600_000) })
            }
            let grounding = FrameGrounding(
                roomMaps: roomMaps, silhouettes: silhouettes, isHidden: (0..<used).map { isHidden($0) }, shots: shots, ideal: ideal,
                lidar: lidar, measured: measured, pictures: pictures)
            let raw = frameMaps
            frameMaps = try concurrentMap(raw.count) { grounding.ground(raw[$0], moment: $0) }
            let losses = try tools.moving.dropContradictions(&frameMaps)
            let lost = (0..<used).map { i in losses.reduce(0) { $0 + $1[i] } / Float(max(losses.count, 1)) }
            log.append("depth that other cameras contradict: " + lost.map { String(format: "%.0f%%", $0 * 100) }.joined(separator: " "))
        }
    }
#endif
