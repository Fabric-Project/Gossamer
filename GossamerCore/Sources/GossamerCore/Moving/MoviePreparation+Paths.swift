#if os(macOS) // Moving splats are only made on Macs.
    import AVFoundation
    import simd

    /// What is different if the cameras moved while they filmed. No picture shows an empty room then, so what moves is found by comparing moments.
    extension MoviePreparation
    {
        /// At so many moments, what stands still becomes points too.
        private static let stillMoments = 8
        /// If more of a picture differs from the empty room, the light did.
        private static let mostDifferent = 0.6

        /// Depth of all moments at one scale, silhouettes of what moves, and points on everything
        func comparePaths() throws -> [MovingScene.Point]
        {
            let points = matched.map(\.position)
            let scales: [Float]
            (frameMaps, scales) = try Self.fitted(frameMaps, to: points)
            let found = scales.sorted()
            log.append(String(format: "depth times %.3f to match the points, from %.3f to %.3f", found[found.count / 2], found[0], found[found.count - 1]))
            try groundMoments()
            let all = frameMaps
            let losses = try tools.moving.dropContradictions(&frameMaps)
            let lost = (0..<used).map { i in losses.reduce(0) { $0 + $1[i] } / Float(max(losses.count, 1)) }
            log.append("depth that other cameras contradict: " + lost.map { String(format: "%.0f%%", $0 * 100) }.joined(separator: " "))
            silhouettes = try outlines(all, of: 0..<used)
            logSilhouettes()
            try addHeldOut(points)
            for k in frameMaps.indices
            {
                for i in frameMaps[k].indices
                {
                    let outline = silhouettes[k][i]
                    frameMaps[k][i].markPeople { outline[core: $0] == 1 }
                }
            }
            return scenePoints()
        }

        /// The network tells the shape of each moment, and points that stand still its size.
        private static func fitted(_ raw: [[DepthMap]], to points: [SIMD3<Float>]) throws -> (maps: [[DepthMap]], scales: [Float])
        {
            let fitted = try concurrentMap(raw.count) { k in
                var maps = raw[k]
                let scale = DepthMap.fit(&maps, to: points)
                return (maps, scale)
            }
            return (fitted.map(\.0), fitted.map(\.1))
        }

        /// LiDAR is more exact than the network, where a phone has it.
        private func groundMoments() throws
        {
            let captures = try findCaptures()
            let (times, maps, count) = (frameTimes, frameMaps, used)
            let placed = maps.indices.map { k in (0..<count).map { shot($0, frame: k * every) } }
            let measured = try concurrentMap(captures.count) { i -> [(Int, DepthMap)] in
                guard let capture = captures[i] else
                {
                    return []
                }
                let pictures = try capture.depths(at: times.map { CMTime(seconds: $0[i], preferredTimescale: 600_000) })
                return pictures.enumerated().compactMap { k, picture in
                    picture.flatMap { Lidar.map($0, placed[k][i], ideal: maps[k][i].camera) }.map { (k * count + i, $0) }
                }
            }
            let all = Dictionary(uniqueKeysWithValues: measured.flatMap { $0 })
            guard !all.isEmpty else
            {
                return
            }
            guard let lidar = try Lidar(all, points: matched.map(\.position)) else
            {
                log.append("LiDAR left out, for it doesn't fit the points")
                return
            }
            let text = "LiDAR of \(lidar.maps.count) frames, %.3f units per meter, \(lidar.contradicting) left out"
            log.append(String(format: text, lidar.scale))
            frameMaps = try concurrentMap(maps.count) { k in
                var own = maps[k]
                for i in 0..<count
                {
                    if let map = lidar.maps[k * count + i]
                    {
                        own[i].ground(on: map)
                    }
                }
                return own
            }
        }

        /// Per moment and camera, 1 where something moves or somebody is
        private func findMoves(_ maps: [[DepthMap]], of some: Range<Int>) throws -> [[MTLBuffer]]
        {
            let views = maps.indices.flatMap { k in
                some.map { i in
                    MovingGPU.MomentView(
                        camera: i, moment: k, picture: framePictures[k][i], map: maps[k][i], gain: paths[i].place(at: moment(k)).gain)
                }
            }
            let moves = try tools.moving.moves(views)
            // Somebody who sits still would melt into the room, and then move after all.
            let people = try tools.people.masks(views.map { ($0.picture.pixels, $0.picture.width, $0.picture.height) })
            for (mask, somebody) in zip(moves, people)
            {
                somebody.map { Self.add($0, to: mask) }
            }
            try addDifferences(to: moves, of: some)
            return maps.indices.map { k in Array(moves[k * some.count..<(k + 1) * some.count]) }
        }

        private static func add(_ more: MTLBuffer, to mask: MTLBuffer)
        {
            let (to, from) = (mask.contents().assumingMemoryBound(to: UInt8.self), more.contents().assumingMemoryBound(to: UInt8.self))
            for p in 0..<min(mask.length, more.length) where from[p] != 0
            {
                to[p] = 1
            }
        }

        /// Cameras that stood still also know the empty room. `masks` has those of each moment one after the other.
        private func addDifferences(to masks: [MTLBuffer], of some: Range<Int>) throws
        {
            var used: [String] = []
            for i in some
            {
                guard let room = standingRooms[shots[i].photo] else
                {
                    continue
                }
                let empty = try corrected(i, [room.photo], inputs[i])[0]
                let found = try tools.moving.silhouettes(framePictures.map { ($0[i], empty, nil) }, findsPeople: false)
                let shares = found.map { one in Double(one.mask.count { $0 == 1 }) / Double(one.mask.count) }
                for (k, one) in found.enumerated() where shares[k] <= Self.mostDifferent
                {
                    Self.add(one.mask.buffer, to: masks[k * some.count + i - some.lowerBound])
                }
                used.append(String(format: "%.0f%%", 100 * shares.sorted()[shares.count / 2]))
            }
            if !used.isEmpty
            {
                log.append("differs from the empty room, for cameras that stood still: " + used.joined(separator: " "))
            }
        }

        /// Per moment, what moves in some of the shots
        private func outlines(_ maps: [[DepthMap]], of some: Range<Int>) throws -> [[VisualHull.Silhouette]]
        {
            let masks = try findMoves(maps, of: some)
            let found = try tools.moving.silhouettes(
                masks.indices.flatMap { k in some.map { (framePictures[k][$0], nil, masks[k][$0 - some.lowerBound]) } }, findsPeople: true, cleans: true)
            return masks.indices.map { k in Array(found[k * some.count..<(k + 1) * some.count]) }
        }

        /// What is held out is only looked at once all that training starts from is settled.
        private func addHeldOut(_ points: [SIMD3<Float>]) throws
        {
            guard used < shots.count else
            {
                return
            }
            let found = try outlines(Self.fitted(scoringMaps, to: points).maps, of: used..<shots.count)
            scoringMaps = []
            for (k, own) in found.enumerated()
            {
                for (i, silhouette) in own.enumerated()
                {
                    let one = unusedFrames[i * silhouettes.count + k]
                    held.append(HeldOutFrame(movie: shots[used + i].photo, image: one.image, camera: one.camera, silhouette: silhouette))
                }
            }
        }

        /// What moves gets points at each moment, and the rest once.
        private func scenePoints() -> [MovingScene.Point]
        {
            var moving: [MovingScene.Point] = []
            var still: [ColmapScene.Point] = []
            let step = max(1, frameMaps.count / Self.stillMoments)
            for k in frameMaps.indices
            {
                var own: [ColmapScene.Point] = []
                for i in 0..<used
                {
                    let outline = silhouettes[k][i]
                    own += frameMaps[k][i].points(framePictures[k][i]) { outline[core: $0] == 0 }
                    if k % step == 0
                    {
                        still += frameMaps[k][i].points(framePictures[k][i]) { outline[$0] == 1 }
                    }
                }
                let time = Float(moment(k) - settings.start)
                moving += own.map { MovingScene.Point(position: $0.position, color: $0.color, time: time) }
            }
            let room = DepthMap.thinned(still)
            log.append("points on what moves: \(moving.count), on what stands still: \(matched.count) matched, \(room.count) from depth")
            return moving + (matched + room).map { .init(position: $0.position, color: $0.color, time: nil) }
        }

        /// When the pictures with depth were taken, counted like `MovieSettings.start`
        private func moment(_ k: Int) -> Double
        {
            settings.start + Double(k * every) / frameRate
        }
    }
#endif
