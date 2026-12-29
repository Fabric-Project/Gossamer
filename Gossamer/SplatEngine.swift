import Foundation
import GossamerCore
import Metal
import QuartzCore
import Synchronization

/// Runs one job on its own queue. The trainer never leaves that queue, which is also where the preview is drawn.
@available(iOS 18, *) final class SplatEngine: @unchecked Sendable
{
    /// Shared by all jobs, so that a new one only starts once the one that was stopped has let go of the GPU and its memory.
    private static let queue = DispatchQueue(label: "local.gossamer.engine", qos: .userInitiated)
    private var queue: DispatchQueue { Self.queue }
    private let isStopped = Atomic(false)
    /// Since when the job is paused. This and the next four are guarded by `resumed`.
    private var pausedSince: Date?
    /// Seconds of all pauses that are over
    private var pausedTime = 0.0
    /// Whether the splat can be looked at from other sides during this pause
    private var drawsWhilePaused = false
    private var isTraining = false
    /// Whether a paused job waits for something to draw
    private var isHolding = false
    private let resumed = NSCondition()
    private let viewport: Viewport
    private var trainer: Trainer? // Only used on `queue`
    private var held: [HeldPhoto] = []
    #if os(macOS)
        private var heldFrames: [HeldOutFrame] = []
    #endif
    /// Where to look from for a picture of the splat
    private var front: Orbit?
    /// Of a moving splat
    private var clip: SavedSplat.Clip?
    /// Gets a trainer with photos for a splat from a project, once that is to go on training
    private var prepare: (() throws -> (trainer: Trainer, held: [HeldPhoto]))?

    init(viewport: Viewport)
    {
        self.viewport = viewport
    }

    func stop()
    {
        isStopped.store(true, ordering: .relaxed)
        pause(false)
    }

    /// Holds the job, or lets it go on. iOS ends all work on the GPU that an app starts while it isn't in front, so don't let it draw then.
    func pause(_ pauses: Bool, draws: Bool = false)
    {
        resumed.withLock {
            drawsWhilePaused = draws
            if let since = pausedSince, !pauses
            {
                pausedTime += Date().timeIntervalSince(since)
                pausedSince = nil
            }
            else if pauses, pausedSince == nil
            {
                pausedSince = Date()
            }
            resumed.broadcast()
        }
    }

    /// The time without that of pauses
    private func workingTime() -> Date
    {
        resumed.withLock { (pausedSince ?? Date()).addingTimeInterval(-pausedTime) }
    }

    func start(_ work: Work, report: @escaping @Sendable (Event) -> Void)
    {
        queue.async { [self] in
            let activity = ProcessInfo.processInfo.beginActivity(
                options: [.userInitiated, .idleSystemSleepDisabled], reason: "Making a splat")
            defer { ProcessInfo.processInfo.endActivity(activity) }
            do
            {
                try Interruption.$check.withValue({ [self] in try checkStopped() }) {
                    try Interruption.$clock.withValue({ [self] in workingTime() }) { try make(work, report) }
                }
            }
            catch  where isStopped.load(ordering: .relaxed)
            { // Whatever the error: some parts turn it into their own
                trainer = nil
                report(.stopped)
            }
            catch
            {
                trainer = nil
                report(.failed(error.localizedDescription))
            }
        }
    }

    private func make(_ work: Work, _ report: @escaping @Sendable (Event) -> Void) throws
    {
        switch work
        {
        case .photos(let photos, let settings, let known): try make(photos, settings, known, report)
        #if os(macOS)
            case .movies(let movies, let settings, let known): try make(movies, settings, known, report)
        #endif
        }
    }

    /// Waits while the job is paused, but draws the splat as it is by then, so that one can still look around.
    private func holdWhilePaused(drawing trainer: Trainer) throws
    {
        guard resumed.withLock({ pausedSince != nil && drawsWhilePaused }) else
        {
            return
        }
        let wasSmooth = viewport.playSmoothly(true)
        defer
        {
            viewport.playSmoothly(wasSmooth)
            resumed.withLock { isHolding = false }
        }
        while waitsForDrawing()
        {
            _ = try viewport.draw(trainer)
        }
    }

    /// Returns true once there is something to draw, or false once the pause is over.
    private func waitsForDrawing() -> Bool
    {
        resumed.withLock {
            isHolding = true
            while pausedSince != nil, !isStopped.load(ordering: .relaxed), !viewport.needsDrawing.load(ordering: .relaxed)
            {
                resumed.wait()
            }
            return pausedSince != nil && !isStopped.load(ordering: .relaxed)
        }
    }

    /// Lets the job only pause between two steps if it is to draw then: in the middle of one, the splat may be half changed.
    private func whileTraining(_ train: () throws -> Void) rethrows
    {
        resumed.withLock { isTraining = true }
        defer { resumed.withLock { isTraining = false } }
        try train()
    }

    /// Also waits while the job is paused.
    func checkStopped() throws
    {
        resumed.withLock {
            while pausedSince != nil, !(isTraining && drawsWhilePaused), !isStopped.load(ordering: .relaxed)
            {
                resumed.wait()
            }
        }
        if isStopped.load(ordering: .relaxed)
        {
            throw Stopped()
        }
    }

    private static func model(_ name: String) throws -> URL
    {
        guard let url = Bundle.main.url(forResource: name, withExtension: "safetensors") else
        {
            throw GossamerError.model("no \(name) in the app")
        }
        return url
    }

    private static func device() throws -> MTLDevice
    {
        guard let device = MTLCreateSystemDefaultDevice() else
        {
            throw GossamerError.unsupportedDevice("no Metal device")
        }
        return device
    }

    private func make(
        _ photos: [PhotoInfo], _ settings: SplatSettings, _ known: Reconstruction?, _ report: @escaping @Sendable (Event) -> Void
    ) throws
    {
        let device = try Self.device()
        let model = try Self.model("vggt-mu-half")
        let teller = Teller(self, report)
        let trainer: Trainer
        let held: [HeldPhoto]
        do
        { // Gives back the memory of the network before training
            let job = try SplatJob(device: device, photos: photos, model: model, settings: settings, known: known)
            let found = try job.findCameras({ try teller.tell(Progress($0)) }) { [self] scene in
                guard !isStopped.load(ordering: .relaxed) else
                {
                    return
                }
                viewport.show(scene)
                report(.locating(Set(scene.shots.map(\.photo))))
            }
            try checkStopped()
            viewport.show(PreviewScene(found))
            let out = job.heldOut(found)
            report(.placed(found, held: out))
            front = Orbit(found)
            (trainer, held) = try job.makeTrainer(found, holdOut: out)
            try checkStopped()
            viewport.showSplat(from: Orbit(found)) { [weak self] in self?.redraw() }
            var drawn = Date.distantPast
            try whileTraining {
                try job.train(trainer) { progress, training in
                    try holdWhilePaused(drawing: trainer)
                    try teller.tell(Progress(progress))
                    try show(trainer, training, every: 0.25, &drawn, report)
                }
            }
        }
        try finish(trainer, held, report)
    }

    #if os(macOS)
        private func make(
            _ movies: MovieSet, _ settings: MovieSettings, _ known: Reconstruction?, _ report: @escaping @Sendable (Event) -> Void
        ) throws
        {
            let teller = Teller(self, report)
            let trainer: Trainer
            do
            {
                let job = try MovieJob(
                    device: Self.device(), movies: movies, cameraModel: Self.model("vggt-mu-half"), settings: settings, known: known)
                let found = try job.findCameras { try teller.tell(Progress($0)) }
                try checkStopped()
                viewport.show(PreviewScene(found))
                let out = job.heldOut(found)
                report(.placed(found, held: out))
                (trainer, heldFrames) = try job.makeTrainer(found, holdOut: out) { try teller.tell(Progress($0)) }
                try checkStopped()
                clip = .init(frames: job.frameCount, rate: job.frameRate)
                viewport.setLength(Double(job.frameCount) / job.frameRate)
                viewport.showSplat(from: Orbit(found)) { [weak self] in self?.redraw() }
                report(.playing)
                var drawn = Date.distantPast
                try whileTraining {
                    try job.train(trainer) { progress, training in
                        try holdWhilePaused(drawing: trainer)
                        try teller.tell(Progress(progress))
                        try show(trainer, training, every: 0.1, &drawn, report)
                    }
                }
            }
            try finish(trainer, [], report)
            viewport.playSmoothly(true)
        }
    #endif

    /// Draws the splat while it forms: right away while someone turns the view, otherwise now and then.
    private func show(
        _ trainer: Trainer, _ training: TrainingProgress, every seconds: Double, _ drawn: inout Date, _ report: (Event) -> Void
    ) throws
    {
        if Date().timeIntervalSince(drawn) > seconds
        {
            viewport.needsDrawing.store(true, ordering: .relaxed)
        }
        if try viewport.draw(trainer)
        {
            drawn = Date()
        }
        if training.iteration % 10 == 0
        {
            report(
                .training(splats: training.splatCount, loss: training.loss, share: Double(training.iteration) / Double(training.iterations))
            )
        }
    }

    private func finish(_ trainer: Trainer, _ held: [HeldPhoto], _ report: (Event) -> Void) throws
    {
        try checkStopped()
        self.trainer = trainer
        self.held = held
        viewport.needsDrawing.store(true, ordering: .relaxed)
        _ = try viewport.draw(trainer)
        let match = try trainer.photoMatch { try checkStopped() }
        let loss = trainer.meanLoss()
        let heldMatch = try heldMatch(trainer)
        report(.finished(splats: trainer.splatCount, match: match, heldMatch: heldMatch, loss: loss))
    }

    /// How close the splat comes to what was kept out of training, or nil if nothing was
    private func heldMatch(_ trainer: Trainer) throws -> Double?
    {
        #if os(macOS)
            if !heldFrames.isEmpty
            {
                return try trainer.photoMatch(heldFrames) { try checkStopped() }
            }
        #endif
        return try trainer.photoMatch(held) { try checkStopped() }
    }

    /// Shows the splat of a project. Its photos are only read once it is to go on training.
    func open(
        _ saved: SavedSplat, in folder: URL, _ photos: [PhotoInfo], _ found: Reconstruction, _ settings: SplatSettings,
        report: @escaping @Sendable (Event) -> Void
    )
    {
        queue.async { [self] in
            do
            {
                let device = try Self.device()
                viewport.show(PreviewScene(found))
                let trainer = try Trainer(device: device, saved: saved, in: folder, origin: found.origin)
                self.trainer = trainer
                clip = saved.clip
                if let clip
                {
                    report(.placed(found, held: []))
                    viewport.setLength(Double(clip.frames) / clip.rate)
                    report(.playing)
                }
                else
                {
                    let job = try SplatJob(
                        device: device, photos: photos, model: Self.model("vggt-mu-half"), settings: settings, known: found)
                    let out = job.heldOut(found)
                    report(.placed(found, held: out))
                    prepare = {
                        let made = try job.makeTrainer(found, holdOut: out)
                        try made.trainer.restore(saved, from: folder)
                        return made
                    }
                }
                front = Orbit(found)
                viewport.showSplat(from: Orbit(found)) { [weak self] in self?.redraw() }
                _ = try viewport.draw(trainer)
                if clip != nil
                {
                    viewport.playSmoothly(true)
                }
                report(.opened(saved))
            }
            catch
            {
                report(.failed(error.localizedDescription))
            }
        }
    }

    /// Saves a project with the splat as it is now.
    func save(
        _ found: Reconstruction, to folder: URL, photos: [PhotoInfo], use: SavedCameras.Use, results: SavedSplat.Results,
        copiesMedia: Bool, done: @escaping @Sendable (String?) -> Void
    )
    {
        queue.async { [self] in
            do
            {
                guard let trainer else
                {
                    throw GossamerError.scene("There is no splat to save")
                }
                try found.save(
                    to: folder, photos: photos, isMoving: clip != nil, use: use, splat: trainer.saved(results, clip: clip), of: trainer,
                    copiesMedia: copiesMedia)
                done(nil)
            }
            catch
            {
                done(error.localizedDescription)
            }
        }
    }

    /// Goes on with the finished splat. If that is stopped, what it learned until then stays.
    func refine(steps: Int, report: @escaping @Sendable (Event) -> Void)
    {
        queue.async { [self] in
            isStopped.store(false, ordering: .relaxed)
            do
            {
                if let prepare
                {
                    report(.progress(Progress(step: SplatStep.training.rawValue, fraction: 0, remaining: 0)))
                    (trainer, held) = try prepare()
                    self.prepare = nil
                }
            }
            catch
            {
                return report(.failed(error.localizedDescription))
            }
            guard let trainer else
            {
                return
            }
            let start = workingTime()
            var drawn = Date.distantPast
            do
            {
                try trainer.refine(steps: steps) { training in
                    try holdWhilePaused(drawing: trainer)
                    try checkStopped()
                    let share = Double(training.iteration) / Double(training.iterations)
                    if training.iteration % 10 == 0
                    {
                        let left = workingTime().timeIntervalSince(start) * (1 - share) / max(share, 0.01)
                        report(.progress(Progress(step: SplatStep.training.rawValue, fraction: share, remaining: left)))
                    }
                    try show(trainer, training, every: 0.25, &drawn, report)
                }
            }
            catch  where isStopped.load(ordering: .relaxed)
            {
                isStopped.store(false, ordering: .relaxed)
            }
            catch
            {
                return report(.failed(error.localizedDescription))
            }
            do
            {
                try finish(trainer, held, report)
            }
            catch
            {
                report(.failed(error.localizedDescription))
            }
        }
    }

    /// While training runs, the queue is busy and the training loop draws instead.
    private func redraw()
    {
        // A paused job draws by itself.
        let isHeld = resumed.withLock {
            resumed.broadcast()
            return isHolding
        }
        guard !isHeld else
        {
            return
        }
        queue.async { [self] in
            if let trainer { _ = try? viewport.draw(trainer) }
        }
    }

    /// Also draws a small `picture` of a splat that stands still, if asked to, and saves from where next to it.
    func export(to url: URL, picture: URL? = nil, done: @escaping @Sendable (String?) -> Void)
    {
        queue.async { [self] in
            do
            {
                guard let trainer else
                {
                    throw GossamerError.scene("There is no splat to export")
                }
                if let clip
                {
                    try trainer.writeTrigsbin(to: url, frames: clip.frames, frameRate: clip.rate)
                }
                else
                {
                    try trainer.write(to: url)
                }
                if let picture, let front
                {
                    try? trainer.render(front.camera(width: 320, height: 320)).writePNG(to: picture)
                    try? JSONEncoder().encode(front).write(to: picture.deletingPathExtension().appendingPathExtension("json"))
                }
                done(nil)
            }
            catch
            {
                done(error.localizedDescription)
            }
        }
    }
}
