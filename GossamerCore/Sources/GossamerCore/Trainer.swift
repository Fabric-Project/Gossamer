import Dispatch
import Foundation
import Metal
import simd

/// Fits splats to posed photos with the InstantGS schedule.
public final class Trainer
{
    public let options: TrainingOptions
    let gpu: GPU
    let rasterizer: Rasterizer
    let processor: ImageProcessor
    private(set) var state: TrainingState
    let loss: Loss
    private let optimizer: Optimizer
    private let detail: Detail
    /// One per iteration so far, except the one the GPU works on
    private var losses: [Double] = []
    private var lastBatch = 0
    private var schedule: Schedule
    /// Steps of earlier rounds
    private var stepsDone = 0
    /// See `Reconstruction.origin`.
    var origin: Placement?
    let radius: Float
    /// Every photo at 1/1, 1/2 and 1/4 size.
    let targets: [[Target]]
    /// Nearness that some cameras should see, see `Loss.encodeDepthGradient`, and what it is multiplied by
    private let depths: [(target: Target, nearness: Float)]
    /// How many splats to aim for, once known
    private var goal: Int?
    private let most: Int
    /// See `TrainingOptions.dropout`.
    private let dropout: Float
    /// How many there were after the last restructuring
    private var restructured = 0
    private var random: SeededRandom
    /// Apart from the others, so that dropout doesn't change which photos come when
    private var dropoutRandom: SeededRandom
    private var stack: [Int] = []
    private var averages: MTLBuffer?
    /// If `learnsCameras`
    private(set) var cameras: PPISP?
    /// If `adjustsCameras`
    private(set) var poses: CameraPoses?
    let poseSlopes: PoseSlopes
    /// The groups of the photos that the GPU works on
    private var lastPoses: [Int] = []
    /// If `learnsTiming`, and there are clocks to compare
    private(set) var timing: CameraTiming?
    /// The clock of each photo that the GPU works on
    private var lastClocks: [Int?] = []
    private let fisheyeLenses: Set<Int>
    private var controllers: [Int: PPISPController] = [:]
    private var lensNumbers: [PhotoInfo.Lens: Int] = [:]

    /// Learns from the scene's training photos at full size.
    public convenience init(device: MTLDevice, scene: ColmapScene, options: TrainingOptions = TrainingOptions()) throws
    {
        let gpu = try GPU(device: device)
        let infos = try scene.train.map { try PhotoInfo($0.url) }
        let photos = try PhotoSet(infos, processor: ImageProcessor(gpu: gpu), room: 0)
        let lenses = PhotoInfo.lenses(infos)
        var loaded: [TrainingPhoto] = []
        try photos.resized(Array(scene.train.indices), longestSide: nil) {
            loaded += $0.map { TrainingPhoto(image: $0.image, camera: scene.train[$0.photo].camera, lens: lenses[$0.photo]) }
        }
        try self.init(gpu: gpu, photos: loaded, points: scene.points, options: options)
        for (info, number) in zip(infos, lenses)
        {
            lensNumbers[info.lens] = number
        }
    }

    convenience init(gpu: GPU, photos: [TrainingPhoto], points: [ColmapScene.Point], options: TrainingOptions) throws
    {
        try self.init(gpu: gpu, photos: photos, splats: initialSplats(points), motion: nil, options: options)
    }

    init(gpu: GPU, photos: [TrainingPhoto], splats: [Splat], motion: [Motion]?, depths maps: [DepthMap] = [], options: TrainingOptions)
        throws
    {
        self.options = options
        goal = options.splats.map { min($0, options.mostSplats ?? .max) }
        most = options.mostSplats ?? .max
        schedule = Schedule(iterations: max(options.steps, 1000), maxDegree: min(max(options.degree, 0), 3))
        self.gpu = gpu
        processor = try ImageProcessor(gpu: gpu)
        rasterizer = try Rasterizer(gpu: gpu)
        loss = try Loss(gpu: gpu)
        optimizer = try Optimizer(gpu: gpu)
        detail = try Detail(gpu: gpu)
        poseSlopes = try PoseSlopes(gpu: gpu)
        radius = photos.isEmpty ? 1 : ColmapScene.radius(of: photos.map(\.camera))
        random = SeededRandom(state: options.seed)
        dropoutRandom = SeededRandom(state: ~options.seed)
        targets = zip(photos.indices, try Self.pictures(photos, processor)).map { i, levels in
            levels.map { picture in
                let camera = photos[i].camera.resized(width: picture.width, height: picture.height)
                return Target(
                    photo: photos[i].source ?? i, lens: photos[i].lens, exposure: photos[i].exposure, camera: camera,
                    pixels: picture.pixels,
                    part: photos[i].fisheye.map { PPISP.Part(camera, $0.side, of: $0.lens) } ?? PPISP.Part(),
                    pose: photos[i].pose ?? photos[i].source ?? i, clock: photos[i].clock)
            }
        }
        dropout = options.dropout(cameras: Set(targets.map { $0[0].pose! }).count)
        poses = options.adjustsCameras ? CameraPoses(targets.map { ($0[0].pose!, $0[0].camera) }, distance: radius) : nil
        // Parts of one photo share its exposure and colors.
        var whole: [Int: TrainingPhoto] = [:]
        for (i, photo) in photos.enumerated() where whole[photo.source ?? i] == nil
        {
            whole[photo.source ?? i] = photo
        }
        let wholes = whole.keys.sorted().map { whole[$0]! }
        cameras =
            options.learnsCameras
            ? try PPISP(gpu: gpu, lenses: wholes.map(\.lens), start: wholes.flatMap { PPISP.photo(matching: $0.gain) }) : nil
        fisheyeLenses = Set(photos.filter { $0.fisheye != nil }.map(\.lens))
        depths =
            try options.depth > 0
            ? maps.compactMap { map in
                guard let (values, nearness) = map.target() else
                {
                    return nil
                }
                guard let buffer = gpu.device.makeBuffer(bytes: values, length: values.count * 4) else
                {
                    throw GossamerError.gpu("no memory for depth")
                }
                return (Target(photo: 0, lens: 0, exposure: 0, camera: map.camera, pixels: .memory(buffer), pose: map.pose, clock: map.clock), nearness)
            } : []
        state = try TrainingState(device: gpu.device, geometry: splats.flatMap(\.floats), rest: nil, motion: motion, step: 0)
        // Phones are short of the memory it takes.
        state.gatherer = SpareBuffers.isWorthwhile ? try SplatGatherer(gpu: gpu) : nil
    }

    /// Each photo at 1/1, 1/2 and 1/4 size
    private static func pictures(_ photos: [TrainingPhoto], _ processor: ImageProcessor) throws -> [[StoredPicture]]
    {
        let images = photos.compactMap(\.image)
        guard images.count == photos.count else
        {
            precondition(images.isEmpty && photos.allSatisfy { $0.stored.count == 3 })
            return photos.map(\.stored)
        }
        let levels = [images, try processor.shrink(images, by: 2), try processor.shrink(images, by: 4)]
        return photos.indices.map { i in
            levels.map { StoredPicture(pixels: .memory($0[i].pixels), width: $0[i].width, height: $0[i].height) }
        }
    }

    public var splatCount: Int { state.model.count }
    var photoCount: Int { targets.count }

    /// Goes on from other splats, as if there had been no steps yet.
    func replace(_ state: TrainingState, cameras: PPISP?)
    {
        self.state = state
        self.cameras = cameras
        averages = nil
        controllers = [:]
        stepsDone = 0
    }

    /// Milliseconds of GPU time per stage so far. Only recorded while training with `profile`.
    public var stageMilliseconds: [String: Double]
    {
        gpu.timings.reduce(into: [:]) { $0[$1.stage, default: 0] += $1.seconds * 1000 }
    }

    /// `progress` may throw to stop, or call `draw` or `render`. `profile` runs every stage on its own to time it, which slows
    /// training down.
    public func train(profile: Bool = false, progress: (TrainingProgress) throws -> Void = { _ in }) throws
    {
        gpu.isDeferred = !profile
        defer { gpu.isDeferred = false }
        let start = Date()
        defer { stepsDone += schedule.iterations - 1 }
        for i in 1..<schedule.iterations
        {
            try autoreleasepool { try step(i) } // Or replaced buffers stay until training ends
            try progress(
                TrainingProgress(
                    iteration: i, iterations: schedule.iterations, splatCount: splatCount, seconds: Date().timeIntervalSince(start),
                    loss: meanLoss(20)))
        }
        try gpu.commit(wait: true)
        noteLoss()
        applyAverages()
    }

    /// Goes on with a trained splat for some steps, at full size and in small moves. The number of splats stays as it is. If `progress` throws,
    /// the splat is as good as it was by then.
    public func refine(steps: Int, progress: (TrainingProgress) throws -> Void = { _ in }) throws
    {
        schedule = Schedule(iterations: max(steps, 100) + 1, maxDegree: schedule.maxDegree, refines: true)
        averages = nil
        try train(progress: progress)
    }

    /// Mean loss of the last `count` iterations.
    public func meanLoss(_ count: Int = 100) -> Double
    {
        losses.suffix(count).reduce(0, +) / Double(max(min(losses.count, count), 1))
    }

    /// Reads the loss of the last batch. The GPU must be idle.
    private func noteLoss()
    {
        guard lastBatch > 0 else
        {
            return
        }
        losses.append(Double(loss.takeTotal()) / Double(lastBatch))
        lastBatch = 0
    }

    private func step(_ i: Int) throws
    {
        let level = schedule.downscale(i).trailingZeroBitCount
        let batch = try nextBatch(schedule.batch(i)).map { try timed(posed(targets[$0][level])).loaded() }
        readAhead(i + 1)
        let depth = depths.randomElement(using: &random).map { (target: timed(posed($0.target)), nearness: $0.nearness) }
        let slots = batch.count + (depth == nil ? 0 : 1)
        var settings = options.renderSettings
        settings.dropout = dropout * schedule.dropoutShare(i)
        var passes = try batch.enumerated().map { slot, target in
            settings.seed = settings.dropout > 0 ? UInt32.random(in: 0...UInt32.max, using: &dropoutRandom) : 0
            return try rasterizer.encodeProjection(
                state.model, camera: target.camera, degree: schedule.degree(i), settings: settings, slot: slot, slots: slots)
        }
        if let depth
        {
            passes.append(try encodeProjection(depth, slots: slots))
        }
        try gpu.commit(wait: true)
        noteLoss()
        try updatePoses(i, next: batch)
        let timeSlopes = try updateTiming(i, next: batch)
        lastBatch = batch.count
        cameras?.update(rate: schedule.cameraRate(i))
        for slot in batch.indices
        {
            passes[slot].collectsStatistics = schedule.collectsDensityStatistics(i)
        }
        let images = try rasterizer.encodeRender(&passes)
        var gradients = try batch.indices.map { try encodeLoss(of: images[$0], batch[$0], slot: $0) }
        if let depth
        {
            gradients.append(try encodeDepthLoss(of: images[batch.count], depth.target, slot: batch.count))
        }
        _ = try rasterizer.encodeBackward(passes, imageGradients: gradients)
        if schedule.collectsDetailStatistics(i)
        {
            for slot in batch.indices
            {
                try encodeDetail(passes[slot], batch[slot], imageGradient: gradients[slot])
            }
        }
        var penalties = schedule.penalties(i)
        if schedule.fades(i)
        {
            penalties.fade = options.fade
        }
        if let poses
        {
            try poseSlopes.encode(
                state.model, passes: Array(passes.prefix(batch.count)), rasterizer: rasterizer, pivots: batch.map { poses.pivot($0.pose!) },
                every: 4, from: i % 4)
        }
        try optimizer.encodeStep(
            state, passes: passes, rasterizer: rasterizer, step: stepsDone + i, rates: schedule.rates(i, radius: radius),
            penalties: penalties, collectsStatistics: schedule.collectsDensityStatistics(i),
            timeSlopes: timeSlopes)
        if let averages
        {
            try optimizer.encodeAverages(state.model, into: averages, decay: schedule.averagingDecay)
        }
        try gpu.commit(wait: false)
        if let event = schedule.event(i)
        {
            try gpu.commit(wait: true)
            try carryOut(event, step: i)
            try giveBackMemory(after: i)
        }
        if i == schedule.averagingStart
        {
            averages = try gpu.buffer("averages", length: state.model.count * 16)
            try optimizer.encodeAverages(state.model, into: averages!, decay: 0)
        }
    }

    // MARK: Poses

    /// The same, but seen from where its camera is now believed to be
    private func posed(_ target: Target) -> Target
    {
        guard let poses, let pose = target.pose else
        {
            return target
        }
        var target = target
        target.camera = poses.shifts[pose].applied(to: target.camera)
        return target
    }

    /// Learns from the batch before. The GPU must be idle.
    private func updatePoses(_ i: Int, next: [Target]) throws
    {
        guard poses != nil else
        {
            return
        }
        let slopes = try poseSlopes.read(lastPoses.count)
        poses!.update(Array(zip(lastPoses, slopes)).map { (group: $0, slope: $1) }, rate: schedule.poseRate(i))
        lastPoses = next.map { $0.pose! }
    }

    // MARK: Timing

    /// Compares the clocks from now on, if there are at least two. None is believed to be off by more than `limit` seconds.
    func learnTiming(limit: Double)
    {
        let clocks = Set(targets.compactMap { $0[0].clock })
        timing = options.learnsTiming == true && clocks.count > 1 ? CameraTiming(clocks: clocks.max()! + 1, limit: limit) : nil
    }

    /// The same, but taken when its clock is now believed to have taken it
    private func timed(_ target: Target) -> Target
    {
        guard let timing, let clock = target.clock else
        {
            return target
        }
        var target = target
        target.camera.time += Float(timing.delays[clock])
        return target
    }

    /// Learns from the batch before, and returns where to add up the slopes of the `next` one. The GPU must be idle.
    private func updateTiming(_ i: Int, next: [Target]) throws -> MTLBuffer?
    {
        guard timing != nil else
        {
            return nil
        }
        let buffer = try gpu.buffer("timeSlopes", length: 16 * 4)
        let slopes = buffer.contents().assumingMemoryBound(to: Float.self)
        let found = lastClocks.enumerated().compactMap { k, clock in clock.map { (clock: $0, slope: Double(slopes[k])) } }
        timing!.update(found, rate: schedule.timingRate(i))
        slopes.update(repeating: 0, count: 16)
        lastClocks = next.map(\.clock)
        return buffer
    }

    /// Compares an image with its photo. Returns how each of its pixels should change.
    private func encodeLoss(of image: MTLBuffer, _ target: Target, slot: Int) throws -> MTLBuffer
    {
        let width = target.camera.width
        let height = target.camera.height
        let photo =
            try cameras.map {
                try $0.encodeDevelop(
                    image, $0.settings(photo: target.photo, lens: target.lens), width: width, height: height, part: target.part)
            } ?? image
        let gradient = try loss.encodeGradient(
            image: photo, target: target.pixels.buffer(), width: width, height: height, weights: options.loss, slot: slot)
        try cameras?.encodeGradient(
            image, gradient, photo: target.photo, lens: target.lens, width: width, height: height, part: target.part)
        return gradient
    }

    /// Finds out which splats are too coarse or too fine for the photo.
    private func encodeDetail(_ pass: Rasterizer.Pass, _ target: Target, imageGradient: MTLBuffer) throws
    {
        let map = try detail.encodeMap(target.pixels.buffer(), width: target.camera.width, height: target.camera.height)
        try detail.encodeStatistics(
            state, pass: pass, rasterizer: rasterizer, map: map, imageGradient: imageGradient,
            seed: UInt32.random(in: 0...UInt32.max, using: &random))
    }

    private func encodeProjection(_ depth: (target: Target, nearness: Float), slots: Int) throws -> Rasterizer.Pass
    {
        var settings = options.renderSettings
        settings.background = .zero
        settings.nearness = depth.nearness
        return try rasterizer.encodeProjection(
            state.model, camera: depth.target.camera, degree: 0, settings: settings, slot: slots - 1, slots: slots)
    }

    /// The same as `encodeLoss` for a depth map
    private func encodeDepthLoss(of image: MTLBuffer, _ target: Target, slot: Int) throws -> MTLBuffer
    {
        try loss.encodeDepthGradient(
            image: image, target: target.pixels.buffer(), pixels: target.camera.width * target.camera.height, weight: options.depth, slot: slot)
    }

    /// Changes the number of splats. The GPU must be idle.
    private func carryOut(_ event: Schedule.Event, step: Int) throws
    {
        switch event
        {
        case .structure:
            try Densifier.restructure(state, step: step, radius: radius, removing: 0.25, atMost: goal ?? most)
            restructured = splatCount
        case .longAxisSplit: try splitLongAxes(step: step)
        case .opacityDecay: Densifier.decayOpacity(state, step: step)
        case .prune: try Densifier.prune(state)
        }
    }

    /// Lets go of what no later step needs.
    private func giveBackMemory(after step: Int) throws
    {
        if !schedule.needsDetail(after: step)
        {
            try state.forgetDetail()
        }
        if !schedule.changesCount(after: step)
        {
            state.spares.forget()
        }
    }

    /// Grows by the same factor each time, for early on it is not yet known where many splats are needed.
    private func splitLongAxes(step: Int) throws
    {
        let left = schedule.splitsLeft(step)
        let growth = goal.map { pow(max(Double($0) / Double(max(splatCount, 1)), 1), 1 / Double(left)) } ?? 1
        let atLeast = growth > 1 ? Int(Double(splatCount) * growth) : 0
        try Densifier.splitLongAxes(state, step: step, atLeast: atLeast, atMost: goal ?? most)
        if left == 5, options.splats == nil, options.density != 0.5
        {
            goal = goalForDensity()
        }
    }

    /// How many splats `density` stands for. By now they have split twice since they were last restructured, and how much that added
    /// tells how many the photos ask for in the end: within 7% on Truck, Stump and Bonsai.
    private func goalForDensity() -> Int
    {
        let usual = 1.2 * Double(splatCount) * Double(splatCount) / Double(max(restructured, 1))
        // Training takes about 1.8 KB per splat, and for a moment some more.
        let others = Double(gpu.device.currentAllocatedSize) - 1800 * Double(splatCount) - Double(state.spares.bytes)
        let room = (0.8 * Double(gpu.device.recommendedMaxWorkingSetSize) - others) / 2000
        return min(Int(min(usual * TrainingOptions.splatShare(density: options.density), max(room, usual))), most)
    }

    /// Uses the averaged scales and opacities, which are less noisy than the last ones.
    private func applyAverages()
    {
        guard let values = averages?.contents().assumingMemoryBound(to: SIMD4<Float>.self) else
        {
            return
        }
        for i in 0..<state.model.count
        {
            for k in 0..<3
            {
                state.splats[i * Splat.floatCount + 3 + k] = values[i][k]
            }
            state.splats[i * Splat.floatCount + 10] = values[i].w
        }
        state.model.boxes = nil
        averages = nil
    }

    /// Lets the disk work on the photos of step `i` while the GPU is busy with the one before. Most of the time, `nextBatch` takes the last ones.
    private func readAhead(_ i: Int)
    {
        guard i < schedule.iterations, let first = targets.first?.first, case .file(let file, _) = first.pixels else
        {
            return
        }
        let level = schedule.downscale(i).trailingZeroBitCount
        file.readAhead(stack.suffix(schedule.batch(i)).map { targets[$0][level].pixels })
    }

    /// Draws photos without repeats until all have been used, then starts over.
    private func nextBatch(_ size: Int) -> [Int]
    {
        var batch: [Int] = []
        var skipped: [Int] = []
        while batch.count < min(size, targets.count)
        {
            if stack.isEmpty
            {
                stack = Array(targets.indices).shuffled(using: &random)
            }
            let next = stack.removeLast()
            if batch.contains(next)
            {
                skipped.append(next)
            }
            else
            {
                batch.append(next)
            }
        }
        stack += skipped
        return batch
    }

    /// Draws what `camera` sees into a texture of its size, which holds display values.
    public func draw(_ camera: Camera, to texture: MTLTexture) throws
    {
        precondition(camera.width == texture.width && camera.height == texture.height)
        let (_, image) = try rasterizer.render(state.model, camera: camera, degree: schedule.maxDegree, settings: options.renderSettings)
        let shown = try cameras.map { try $0.encodeDevelop(image, $0.look, width: camera.width, height: camera.height) } ?? image
        try gpu.run("present") { try processor.present(shown, to: texture, $0) }
        try gpu.commit(wait: true)
    }

    /// How close the splat comes to the photos it learned from, in dB (PSNR), as the mean over at most `limit` of them. `check`
    /// may throw to stop. Photos it never saw would score lower.
    public func photoMatch(limit: Int = 40, check: () throws -> Void = {}) throws -> Double
    {
        let count = min(limit, targets.count)
        return try (0..<count).reduce(0) { sum, i in
            try check()
            let target = timed(posed(targets[i * targets.count / count][0]))
            return try sum
                + autoreleasepool {
                    try psnr(target.pixels.buffer(), target.camera, cameras?.settings(photo: target.photo, lens: target.lens), target.part)
                }
        } / Double(count)
    }

    /// The same for photos that were kept out of training. Nil without any.
    public func photoMatch(_ held: [HeldPhoto], check: () throws -> Void = {}) throws -> Double?
    {
        guard !held.isEmpty else
        {
            return nil
        }
        try learnControllers()
        return try held.reduce(0) { sum, photo in
            try check()
            return try sum
                + autoreleasepool {
                    try psnr(
                        photo.image.pixels, photo.camera, lensSettings(photo.camera, lens: photo.lens, exposure: photo.exposure), photo.part
                    )
                }
        } / Double(held.count)
    }

    /// The same as `ImageQuality.psnr` for what `camera` sees, but quicker.
    func psnr(_ photo: MTLBuffer, _ camera: Camera, _ settings: PPISP.Settings? = nil, _ part: PPISP.Part = .init()) throws -> Double
    {
        return try psnr(photo, render(camera, settings, part), camera)
    }

    func psnr(_ photo: MTLBuffer, _ image: MTLBuffer, _ camera: Camera) throws -> Double
    {
        let width = camera.width
        nonisolated(unsafe) let seen = image.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        nonisolated(unsafe) let truth = photo.contents().assumingMemoryBound(to: SIMD4<UInt8>.self)
        let rows = try concurrentMap(camera.height) { y -> (squares: Double, count: Int) in
            var sum = SIMD4<Float>.zero
            var count = 0
            for i in y * width..<(y + 1) * width where truth[i].w != 0
            {
                count += 1
                let d = (simd_clamp(seen[i], .zero, .one) * 255).rounded(.toNearestOrEven) - SIMD4<Float>(truth[i])
                sum += d * d
            }
            return (Double(sum.x + sum.y + sum.z), count)
        }
        let squares = rows.reduce(0) { $0 + $1.squares } / Double(3 * max(rows.reduce(0) { $0 + $1.count }, 1))
        return 10 * log10(255 * 255 / max(squares, 1e-3))
    }

    private func render(_ camera: Camera, _ settings: PPISP.Settings?, _ part: PPISP.Part = .init()) throws -> MTLBuffer
    {
        let (_, image) = try rasterizer.render(state.model, camera: camera, degree: schedule.maxDegree, settings: options.renderSettings)
        guard let cameras, let settings else
        {
            return image
        }
        let output = try cameras.encodeDevelop(image, settings, width: camera.width, height: camera.height, part: part)
        try gpu.commit(wait: true)
        return output
    }

    /// Teaches a controller for each lens that took enough photos, so that `render` can tell what the lens would have made of a new view.
    /// Exported splats can't use it. Fisheye photos get none, for each of their parts shows another part of the lens.
    public func learnControllers(steps: Int = 1000) throws
    {
        guard let cameras else
        {
            return
        }
        for (lens, targets) in Dictionary(grouping: targets.map { $0[2] }, by: \.lens)
        where targets.count >= 10 && !fisheyeLenses.contains(lens)
        {
            let examples = try targets.map { own in
                try autoreleasepool {
                    let target = posed(own)
                    let pixels = try target.pixels.buffer()
                    let photo = pixels.contents().assumingMemoryBound(to: SIMD4<UInt8>.self)
                    let (w, h) = (target.camera.width, target.camera.height)
                    return PPISPController.Example(
                        image: try squeezed(target.camera),
                        photo: PPISPController.squeeze(width: w, height: h) { i in
                            SIMD3(Float(photo[i].x), Float(photo[i].y), Float(photo[i].z)) / 255
                        }, exposure: target.exposure)
                }
            }
            let camera = targets[0].camera
            let values = Array(cameras.lens(lens))
            controllers[lens] = try PPISPController(
                device: gpu.device, examples: examples,
                falloff: PPISP.falloff(values, width: camera.width, height: camera.height, side: PPISPController.side),
                curve: (0..<3).flatMap { PPISP.curve(values, $0).map { Float($0) } }, steps: steps, seed: options.seed)
        }
    }

    /// Which of the scene's lenses took this photo, for `render`. Nil if none did.
    public func lens(of photo: URL) throws -> Int?
    {
        lensNumbers[try PhotoInfo(photo).lens]
    }

    private func squeezed(_ camera: Camera) throws -> [Float]
    {
        let pixels = try render(camera, nil).contents().assumingMemoryBound(to: SIMD4<Float>.self)
        return PPISPController.squeeze(width: camera.width, height: camera.height) {
            simd_max(SIMD3(pixels[$0].x, pixels[$0].y, pixels[$0].z), .zero)
        }
    }

    /// What was seen from where `photo` was taken, as its lens would show it.
    public func render(_ photo: HeldPhoto) throws -> Photo
    {
        try render(photo.camera, lens: photo.lens, exposure: photo.exposure, part: photo.part)
    }

    /// What `camera` sees. With `lens`, as a photo taken with that lens would show it, and `exposure` in stops if it is known.
    public func render(_ camera: Camera, lens: Int? = nil, exposure: Float = 0) throws -> Photo
    {
        try render(camera, lens: lens, exposure: exposure, part: .init())
    }

    /// What `lens` would make of the light from what `camera` sees, or what the splats are shown with if there is no such lens.
    private func lensSettings(_ camera: Camera, lens: Int?, exposure: Float) throws -> PPISP.Settings?
    {
        guard let cameras, let lens, lens < cameras.lenses else
        {
            return cameras?.look
        }
        let small = camera.resized(width: max(camera.width / 4, 1), height: max(camera.height / 4, 1))
        let photo = try controllers[lens]?.predict(squeezed(small), exposure: exposure) ?? PPISP.plainPhoto
        return .init(photo: photo[...], lens: cameras.lens(lens))
    }

    private func render(_ camera: Camera, lens: Int?, exposure: Float, part: PPISP.Part) throws -> Photo
    {
        let image = try render(camera, lensSettings(camera, lens: lens, exposure: exposure), part)
        let pixels = image.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        var bytes = [UInt8](repeating: 255, count: camera.width * camera.height * 4)
        for i in 0..<camera.width * camera.height
        {
            let color = simd_clamp(pixels[i], SIMD4(repeating: 0), SIMD4(repeating: 1)) * 255
            for c in 0..<3
            {
                bytes[i * 4 + c] = UInt8(color[c].rounded(.toNearestOrEven))
            }
        }
        return Photo(width: camera.width, height: camera.height, rgba: bytes)
    }
}

/// Runs `body` on all cores, and returns its results in order.
func concurrentValues<T: Sendable>(_ count: Int, _ body: @Sendable (Int) -> T) -> [T]
{
    var results = [T?](repeating: nil, count: count)
    results.withUnsafeMutableBufferPointer { buffer in
        nonisolated(unsafe) let output = buffer
        DispatchQueue.concurrentPerform(iterations: count) { output[$0] = body($0) }
    }
    return results.map { $0! }
}

func concurrentMap<T: Sendable>(_ count: Int, _ body: @Sendable (Int) throws -> T) throws -> [T]
{
    var results = [Result<T, any Error>?](repeating: nil, count: count)
    results.withUnsafeMutableBufferPointer { buffer in
        nonisolated(unsafe) let output = buffer
        DispatchQueue.concurrentPerform(iterations: count) { i in output[i] = Result { try body(i) } }
    }
    return try results.map { try $0!.get() }
}
