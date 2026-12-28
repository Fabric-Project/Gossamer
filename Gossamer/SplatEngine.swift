import Foundation
import GossamerCore
import Metal
import QuartzCore
import Synchronization

/// Runs one job on its own queue. The trainer never leaves that queue, which is also where the preview is drawn.
final class SplatEngine: @unchecked Sendable
{
    /// Shared by all jobs, so that a new one only starts once the one that was stopped has let go of the GPU and its memory.
    private static let queue = DispatchQueue(label: "local.gossamer.engine", qos: .userInitiated)
    private var queue: DispatchQueue { Self.queue }
    private let isStopped = Atomic(false)
    private let viewport: Viewport
    private var trainer: Trainer? // Only used on `queue`

    init(viewport: Viewport)
    {
        self.viewport = viewport
    }

    func stop()
    {
        isStopped.store(true, ordering: .relaxed)
    }

    func start(_ photos: [PhotoInfo], _ settings: SplatSettings, report: @escaping @Sendable (Event) -> Void)
    {
        queue.async { [self] in
            let activity = ProcessInfo.processInfo.beginActivity(
                options: [.userInitiated, .idleSystemSleepDisabled], reason: "Making a splat")
            defer { ProcessInfo.processInfo.endActivity(activity) }
            do
            {
                try Interruption.$check.withValue({ [self] in try checkStopped() }) { try make(photos, settings, report) }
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

    private func checkStopped() throws
    {
        if isStopped.load(ordering: .relaxed)
        {
            throw Stopped()
        }
    }

    private func make(_ photos: [PhotoInfo], _ settings: SplatSettings, _ report: @escaping @Sendable (Event) -> Void) throws
    {
        guard let device = MTLCreateSystemDefaultDevice() else
        {
            throw GossamerError.unsupportedDevice("no Metal device")
        }
        guard let model = Bundle.main.url(forResource: "vggt-mu-half", withExtension: "safetensors") else
        {
            throw GossamerError.model("no model in the app")
        }
        // A few reports per second are enough for the window.
        var last = Date.distantPast
        var lastStep: SplatStep?
        let tell = { [self] (progress: SplatProgress) in
            try checkStopped()
            guard progress.step != lastStep || Date().timeIntervalSince(last) > 0.2 else
            {
                return
            }
            last = Date()
            lastStep = progress.step
            report(.progress(progress))
        }
        let (trainer, held) = try train(try SplatJob(device: device, photos: photos, model: model, settings: settings), tell, report)
        self.trainer = trainer
        viewport.needsDrawing.store(true, ordering: .relaxed)
        _ = try viewport.draw(trainer)
        let match = try trainer.photoMatch { try checkStopped() }
        let loss = trainer.meanLoss()
        let heldMatch = try trainer.photoMatch(held) { try checkStopped() }
        report(.finished(splats: trainer.splatCount, match: match, heldMatch: heldMatch, loss: loss))
    }

    /// Finds the cameras, then trains. Gives back the memory of the network in between, and that of the job at the end.
    private func train(
        _ job: SplatJob, _ tell: @escaping (SplatProgress) throws -> Void, _ report: @escaping @Sendable (Event) -> Void
    ) throws -> (trainer: Trainer, held: [HeldPhoto])
    {
        let found = try job.findCameras(tell) { [self] scene in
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
        let (trainer, held) = try job.makeTrainer(found, holdOut: out)
        try checkStopped()
        viewport.showSplat(from: Orbit(found)) { [weak self] in self?.redraw() }
        var drawn = Date.distantPast
        try job.train(trainer) { progress, training in
            try tell(progress)
            // Right away while someone turns the view, otherwise now and then to show how it forms.
            if Date().timeIntervalSince(drawn) > 0.25
            {
                viewport.needsDrawing.store(true, ordering: .relaxed)
            }
            if try viewport.draw(trainer)
            {
                drawn = Date()
            }
            if training.iteration % 10 == 0
            {
                let share = Double(training.iteration) / Double(training.iterations)
                report(.training(splats: training.splatCount, loss: training.loss, share: share))
            }
        }
        return (trainer, held)
    }

    /// While training runs, the queue is busy and the training loop draws instead.
    private func redraw()
    {
        queue.async { [self] in
            if let trainer { _ = try? viewport.draw(trainer) }
        }
    }

    func export(to url: URL, done: @escaping @Sendable (String?) -> Void)
    {
        queue.async { [self] in
            do
            {
                guard let trainer else
                {
                    throw GossamerError.scene("There is no splat to export")
                }
                try trainer.write(to: url)
                done(nil)
            }
            catch
            {
                done(error.localizedDescription)
            }
        }
    }
}
