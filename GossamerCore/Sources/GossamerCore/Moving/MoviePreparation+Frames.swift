#if os(macOS) // Moving splats are only made on Macs.
    import AVFoundation
    import Metal
    import simd

    extension MoviePreparation
    {
        private static let atOnce = 12

        /// Reads all frames, and finds silhouettes and depth in some of them.
        func readFrames(_ report: (Double) throws -> Void) throws
        {
            let smallRooms = try paths.isEmpty ? shrinkRooms() : []
            let queues = try startQueues()
            let starts = Array(stride(from: 0, to: frameCount, by: Self.atOnce))
            for (done, start) in starts.enumerated()
            {
                try report(0.8 * Double(done) / Double(starts.count))
                try autoreleasepool {
                    try add(next(start..<min(start + Self.atOnce, frameCount), queues), smallRooms)
                }
            }
        }

        private func shrinkRooms() throws -> [PixelImage]
        {
            logRooms()
            return try shots.indices.map {
                try corrected($0, [rooms[shots[$0].photo].photo], size($0, VisualHull.longestSide), filter: .triangle)[0]
            }
        }

        private func logRooms()
        {
            let shares = rooms.map { room in
                String(format: "%.1f%%", 100 * Double(room.hidden.count { $0 == 1 }) / Double(room.hidden.count))
            }
            let what = findsPeople ? "people" : "whatever differs from the empty room"
            log.append("silhouettes of \(what), room never seen: " + shares.joined(separator: " "))
        }

        /// About 1 GB of frames wait in all, and at least a few of each movie.
        private func startQueues() throws -> [FrameQueue]
        {
            let queues = try shots.map { shot in
                let info = infos[shot.photo]
                let room = 1 << 30 / (shots.count * info.width * info.height * 4)
                let times = (0..<frameCount).map { movies.frameTime(shot.photo, settings.start + Double($0) / frameRate) }
                return try FrameQueue(info, at: times, capacity: min(max(room, 4), 2 * Self.atOnce), device: tools.gpu.device)
            }
            for queue in queues
            {
                queue.start()
            }
            return queues
        }

        private func next(_ range: Range<Int>, _ queues: [FrameQueue]) throws -> Batch
        {
            let read = try Movie.wait {
                try await withThrowingTaskGroup(of: (Int, [FrameQueue.Frame]).self) { group in
                    for (i, queue) in queues.enumerated()
                    {
                        group.addTask { (i, try await queue.next(range.count)) }
                    }
                    return try await group.reduce(into: [[FrameQueue.Frame]](repeating: [], count: queues.count)) { $0[$1.0] = $1.1 }
                }
            }
            return Batch(range: range, read: read, chosen: range.filter { $0 % every == 0 })
        }

        private func add(_ batch: Batch, _ smallRooms: [PixelImage]) throws
        {
            let unused = try addPhotos(batch)
            guard paths.isEmpty else
            {
                try addDepth(batch)
                keep(unused, batch)
                return
            }
            let small = try shots.indices.map { i in
                try corrected(i, batch.chosenPhotos(i), size(i, VisualHull.longestSide), filter: .triangle)
            }
            if settings.training.depth > 0
            {
                try addDepth(batch)
            }
            try addSilhouettes(batch, small, smallRooms, unused)
        }

        /// Those that are shown are only known once all frames were read. Kept by shot, then moment
        private func keep(_ unused: [(image: PixelImage, camera: Camera)], _ batch: Batch)
        {
            let before = framePictures.count - batch.chosen.count
            for i in 0..<shots.count - used
            {
                let own = batch.chosen.map { unused[i * batch.range.count + $0 - batch.range.lowerBound] }
                unusedFrames.insert(contentsOf: own, at: i * (before + batch.chosen.count) + before)
            }
        }

        /// All lenses of a phone share one, and so do phones of one take.
        private func clock(_ i: Int) -> Int?
        {
            movies.shared[shots[i].photo]
        }

        /// When a frame was taken, counted from the start of the splat
        private func time(_ batch: Batch, _ i: Int, _ k: Int) -> Float
        {
            Float(batch.read[i][k].start - movies.starts[shots[i].photo] - settings.start)
        }

        /// Returns the frames of the shots that are held out.
        private func addPhotos(_ batch: Batch) throws -> [(image: PixelImage, camera: Camera)]
        {
            var unused: [(image: PixelImage, camera: Camera)] = []
            for i in shots.indices
            {
                let size = size(i, settings.longestSide)
                for (k, image) in try corrected(i, batch.read[i].map(\.photo), size, frames: Array(batch.range)).enumerated()
                {
                    let frame = batch.range.lowerBound + k
                    var camera = camera(i, size, frame: frame)
                    camera.time = time(batch, i, k)
                    if i < used
                    {
                        photos.append(
                            TrainingPhoto(
                                image: image, camera: camera, lens: i, clock: clock(i), gain: place(i, frame)?.gain ?? shots[i].gain, pose: i))
                    }
                    else
                    {
                        unused.append((image, camera))
                    }
                }
            }
            return unused
        }

        /// The network looks at all pictures of a moment together. So those that are held out may only be among them for what scores them.
        private func addDepth(_ batch: Batch) throws
        {
            let count = paths.isEmpty ? used : shots.count
            let pictures = try (0..<count).map { try corrected($0, batch.chosenPhotos($0), inputs[$0], frames: batch.chosen) }
            for (k, frame) in batch.chosen.enumerated()
            {
                let place = frame - batch.range.lowerBound
                let views = (0..<count).map { i in
                    var camera = camera(i, inputs[i], frame: frame)
                    camera.time = time(batch, i, place)
                    return (picture: pictures[i][k], camera: camera)
                }
                frameTimes.append((0..<used).map { batch.read[$0][place].start })
                var maps = try depth(Array(views.prefix(used)))
                for i in maps.indices
                {
                    maps[i].pose = i
                    maps[i].clock = clock(i)
                }
                frameMaps.append(maps)
                if !paths.isEmpty
                {
                    framePictures.append(views.map(\.picture))
                    scoringMaps.append(used < count ? try depth(views) : [])
                }
            }
        }

        private func addSilhouettes(
            _ batch: Batch, _ small: [[PixelImage]], _ smallRooms: [PixelImage], _ unused: [(image: PixelImage, camera: Camera)]
        ) throws
        {
            let pictures = batch.chosen.indices.flatMap { k in small.map { $0[k] } }
            let masks = findsPeople ? try tools.people.masks(pictures.map { ($0.pixels, $0.width, $0.height) }) : []
            let found = try tools.moving.silhouettes(
                pictures.indices.map { (pictures[$0], smallRooms[$0 % shots.count], findsPeople ? masks[$0] : nil) },
                findsPeople: findsPeople)
            for (k, frame) in batch.chosen.enumerated()
            {
                let views = found[k * shots.count..<(k + 1) * shots.count]
                silhouettes[frame / every] = Array(views.prefix(used))
                for (i, silhouette) in views.dropFirst(used).enumerated()
                {
                    let one = unused[i * batch.range.count + frame - batch.range.lowerBound]
                    held.append(HeldOutFrame(movie: shots[used + i].photo, image: one.image, camera: one.camera, silhouette: silhouette))
                }
            }
        }
    }
#endif
