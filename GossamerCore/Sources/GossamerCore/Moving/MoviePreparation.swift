#if os(macOS) // Moving splats are only made on Macs.
    import AVFoundation
    import Metal
    import simd

    /// Step 2 of `MovieJob`: the frames without their lens's distortion, their depth, and points to start from
    final class MoviePreparation
    {
        /// Points on whoever moves are looked for this often, and there are at most this many each time and in all.
        private static let pointInterval = 0.1, pointsEach = 20_000, pointsInAll = 400_000

        let movies: MovieSet, settings: MovieSettings, tools: Tools
        /// Any frame of each movie
        let infos: [PhotoInfo]
        /// None if the cameras moved
        let rooms: [MovieSet.Room]
        /// If only some cameras moved, the empty rooms of the others, by movie
        var standingRooms: [Int: MovieSet.Room] = [:]
        /// Those that are held out come last. The first `used` ones take part in training.
        let shots: [Reconstruction.Shot], used: Int
        /// The camera of each shot, as if its lens was perfect
        let ideal: [Camera]
        /// How the camera of each shot moved. Empty if all stood still.
        let paths: [CameraPath]
        /// Points that photos show in common
        let matched: [ColmapScene.Point]
        let frameCount: Int, frameRate: Double
        /// Every how many frames there are silhouettes and depth
        let every: Int
        /// Animals and machines only show in how they differ from the room.
        let findsPeople: Bool
        let network: RoomDepth
        /// How large the network wants the picture of each camera
        let inputs: [(width: Int, height: Int)]

        var photos: [TrainingPhoto] = [], held: [HeldOutFrame] = []
        /// Per moment, those of the cameras that are used
        var silhouettes: [[VisualHull.Silhouette]]
        /// What `frameMaps` belong to, and all frames of shots that are held out at these moments. Only kept if the cameras moved.
        var framePictures: [[PixelImage]] = [], unusedFrames: [(image: PixelImage, camera: Camera)] = []
        /// Depth at the moments that also have silhouettes
        var frameMaps: [[DepthMap]] = []
        /// The same of all shots, if the cameras moved and some are held out. Only tells what moves in those.
        var scoringMaps: [[DepthMap]] = []
        /// When each camera took them, in seconds of its movie
        var frameTimes: [[Double]] = []
        private(set) var timings: [(part: String, seconds: Double)] = []
        var log: [String] = []
        private var clock = Date()

        init(
            _ movies: MovieSet, _ found: Reconstruction, _ infos: [PhotoInfo], _ rooms: [MovieSet.Room], holdOut: Set<Int>, settings: MovieSettings,
            frameCount: Int,
            frameRate: Double, tools: Tools
        ) throws
        {
            self.movies = movies
            self.settings = settings
            self.infos = infos
            self.rooms = rooms
            self.tools = tools
            self.frameCount = frameCount
            self.frameRate = frameRate
            var shots = found.shots
            shots.sort { !holdOut.contains($0.photo) && holdOut.contains($1.photo) }
            self.shots = shots
            let used = shots.count { !holdOut.contains($0.photo) }
            self.used = used
            paths = found.paths.isEmpty ? [] : shots.map { found.paths[$0.photo] }
            guard used >= (paths.isEmpty ? 3 : 1) else
            {
                throw GossamerError.scene("Gossamer needs at least 3 movies")
            }
            matched = found.points
            let ideal = shots.map { $0.distortion.corrected($0.camera) }
            self.ideal = ideal
            every = max(1, Int((Self.pointInterval * frameRate).rounded()))
            silhouettes = Array(repeating: [], count: (frameCount + every - 1) / every)
            findsPeople = rooms.count { $0.hasPeople } * 2 > rooms.count
            let network = try RoomDepth(device: tools.gpu.device)
            self.network = network
            inputs = shots.indices.map { network.inputSize(width: ideal[$0].width, height: ideal[$0].height) }
        }

        /// `report` gets the share that is done.
        func makeTrainer(_ report: (Double) throws -> Void) throws -> (trainer: Trainer, held: [HeldOutFrame])
        {
            try readFrames(report)
            lap("read frames")
            try report(0.85)
            let points = try paths.isEmpty ? compareRooms() : comparePaths()
            if !paths.isEmpty
            {
                lap("what moves")
            }
            let scene = MovingScene(
                points: points, pointInterval: Float(Double(every) / frameRate), frameCount: frameCount, frameRate: frameRate)
            let trainer = try Trainer(
                gpu: tools.gpu, scene: scene, photos: photos, depths: frameMaps.flatMap { $0 }, options: settings.training)
            lap("start training")
            return (trainer, held)
        }

        /// Points on everything, with cameras that stood still
        private func compareRooms() throws -> [MovingScene.Point]
        {
            let room = try measureDepth()
            lap("depth")
            return try movingPoints() + (matched + room).map { .init(position: $0.position, color: $0.color, time: nil) }
        }

        private func lap(_ part: String)
        {
            timings.append((part, Date().timeIntervalSince(clock)))
            clock = Date()
        }

        /// Points on whoever moves
        private func movingPoints() throws -> [MovingScene.Point]
        {
            let cameras = (0..<used).map { camera($0, size($0, VisualHull.longestSide)) }
            let hull = VisualHull(cameras, around: matched.map(\.position))
            let limit = min(Self.pointsEach, Self.pointsInAll / silhouettes.count)
            let bodies = try hull.surfaces(silhouettes, limit: limit, tools.moving)
            logSilhouettes()
            silhouettes = []
            log.append("points on whoever moves: " + bodies.map { "\($0.count)" }.joined(separator: " "))
            defer { lap("moving points") }
            return bodies.enumerated().flatMap { k, body in
                body.map { MovingScene.Point(position: $0.position, color: $0.color, time: Float(Double(k * every) / frameRate)) }
            }
        }

        func logSilhouettes()
        {
            let shares = (0..<used).map { i in
                silhouettes.map { 100 * Double($0[i].mask.count { $0 == 1 }) / Double($0[i].mask.count) }.sorted()[silhouettes.count / 2]
            }
            log.append("silhouettes cover " + shares.map { String(format: "%.0f%%", $0) }.joined(separator: " ") + " of the pictures")
        }

        // MARK: Cameras

        /// Pictures of the camera of one shot, as if its lens was perfect. If it shifts, so does the middle of the result.
        func corrected(
            _ i: Int, _ pictures: [DecodedPhoto], _ size: (width: Int, height: Int), frames: [Int] = [], filter: ImageProcessor.Filter = .bicubic
        ) throws -> [PixelImage]
        {
            try tools.processor.process(
                pictures.indices.map { k in
                    let frame = frames.isEmpty ? nil : frames[k]
                    let view = ImageProcessor.View.corrected(
                        camera: shot(i, frame: frame).camera, distortion: shots[i].distortion,
                        ideal: frame.map { camera(i, (ideal[i].width, ideal[i].height), frame: $0) } ?? ideal[i])
                    return (pictures[k], view, size.width, size.height)
                }, filter: filter)
        }

        /// As it was at one of the frames, if it moved
        func shot(_ i: Int, frame: Int?) -> Reconstruction.Shot
        {
            var shot = shots[i]
            if let frame, let place = place(i, frame)
            {
                shot.camera = place.applied(to: shot.camera)
            }
            return shot
        }

        func size(_ i: Int, _ longestSide: Int?) -> (width: Int, height: Int)
        {
            let (width, height) = (ideal[i].width, ideal[i].height)
            let scale = longestSide.map { min(1, Double($0) / Double(max(width, height))) } ?? 1
            return (max(1, Int((Double(width) * scale).rounded())), max(1, Int((Double(height) * scale).rounded())))
        }

        func camera(_ i: Int, _ size: (width: Int, height: Int)) -> Camera
        {
            ideal[i].resized(width: size.width, height: size.height)
        }

        /// The same at one of the frames, for cameras that may have moved
        func camera(_ i: Int, _ size: (width: Int, height: Int), frame: Int) -> Camera
        {
            place(i, frame)?.applied(to: camera(i, size)) ?? camera(i, size)
        }

        func place(_ i: Int, _ frame: Int) -> CameraPath.Place?
        {
            paths.isEmpty ? nil : paths[i].place(at: settings.start + Double(frame) / frameRate)
        }

        func depth(_ views: [(picture: PixelImage, camera: Camera)]) throws -> [DepthMap]
        {
            zip(views, try network.predict(views)).map { DepthMap(camera: $0.camera, values: $1) }
        }
    }
#endif
