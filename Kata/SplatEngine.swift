import Foundation
import KataCore
import Metal
import QuartzCore
import Synchronization

/// Runs one job on its own queue. The trainer never leaves that queue, which is also where the preview is drawn.
final class SplatEngine: @unchecked Sendable {
    enum Event: Sendable {
        case progress(SplatProgress)
        case placed(Placement)
        case training(splats: Int)
        case finished(splats: Int)
        case failed(String)
        case stopped
    }

    /// How well the photos fit together.
    struct Placement: Sendable {
        var leftOut: [LeftOut]
        /// Median distance in pixels between a detail and where its point appears.
        var error: Float
        /// The farthest a pixel moved to correct the lens, as a share of the photo's width.
        var correction: Float
    }

    private struct Stopped: Error {}

    private let queue = DispatchQueue(label: "local.kata.engine", qos: .userInitiated)
    private let isStopped = Atomic(false)
    private let viewport: Viewport
    private var trainer: Trainer? // Only used on `queue`

    init(viewport: Viewport) { self.viewport = viewport }

    func stop() { isStopped.store(true, ordering: .relaxed) }

    func start(_ photos: [PhotoInfo], _ settings: SplatSettings, report: @escaping @Sendable (Event) -> Void) {
        queue.async { [self] in
            let activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .idleSystemSleepDisabled], reason: "Making a splat")
            defer { ProcessInfo.processInfo.endActivity(activity) }
            do {
                try make(photos, settings, report)
            } catch is Stopped {
                trainer = nil
                report(.stopped)
            } catch {
                trainer = nil
                report(.failed(error.localizedDescription))
            }
        }
    }

    private func make(_ photos: [PhotoInfo], _ settings: SplatSettings, _ report: @escaping @Sendable (Event) -> Void) throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw KataError.unsupportedDevice("no Metal device") }
        guard let model = Bundle.main.url(forResource: "vggt-1b-half", withExtension: "safetensors") else { throw KataError.model("no model in the app") }
        // A few reports per second are enough for the window.
        var last = Date.distantPast, lastStep: SplatStep?
        func tell(_ progress: SplatProgress) throws {
            if isStopped.load(ordering: .relaxed) { throw Stopped() }
            guard progress.step != lastStep || Date().timeIntervalSince(last) > 0.2 else { return }
            (last, lastStep) = (Date(), progress.step)
            report(.progress(progress))
        }

        let trainer: Trainer
        do { // Gives back the memory of the network before training
            let job = try SplatJob(device: device, photos: photos, model: model, settings: settings)
            let found = try job.findCameras(tell)
            report(.placed(Placement(leftOut: found.leftOut, error: found.medianError, correction: found.largestCorrection)))
            trainer = try job.makeTrainer(found).trainer
            viewport.look(from: Orbit(found)) { [weak self] in self?.redraw() }
            var drawn = Date.distantPast
            try job.train(trainer) { progress, training in
                try tell(progress)
                // Right away while someone turns the view, otherwise now and then to show how it forms.
                if Date().timeIntervalSince(drawn) > 0.25 { viewport.needsDrawing.store(true, ordering: .relaxed) }
                if try viewport.draw(trainer) { drawn = Date() }
                if training.iteration % 10 == 1 { report(.training(splats: training.splatCount)) }
            }
        }
        self.trainer = trainer
        viewport.needsDrawing.store(true, ordering: .relaxed)
        _ = try viewport.draw(trainer)
        report(.finished(splats: trainer.splatCount))
    }

    /// While training runs, the queue is busy and the training loop draws instead.
    private func redraw() {
        queue.async { [self] in
            if let trainer { _ = try? viewport.draw(trainer) }
        }
    }

    func export(to url: URL, done: @escaping @Sendable (String?) -> Void) {
        queue.async { [self] in
            do {
                guard let trainer else { throw KataError.scene("There is no splat to export") }
                try trainer.write(to: url)
                done(nil)
            } catch { done(error.localizedDescription) }
        }
    }
}

/// The preview's viewpoint and drawing surface, shared between the window and the engine.
final class Viewport: Sendable {
    private struct State: @unchecked Sendable {
        var orbit: Orbit?
        var layer: CAMetalLayer?
        var isVisible = false
        var redraw: (@Sendable () -> Void)?
    }

    private let state = Mutex(State())
    let needsDrawing = Atomic(false)

    func look(from orbit: Orbit, redraw: @escaping @Sendable () -> Void) { state.withLock { ($0.orbit, $0.redraw) = (orbit, redraw) } }
    func clear() { state.withLock { ($0.orbit, $0.redraw) = (nil, nil) } }

    /// The window sizes the layer, the engine draws into it. Core Animation allows both from any thread.
    struct Surface: @unchecked Sendable { let layer: CAMetalLayer }

    func attach(_ surface: Surface?) { state.withLock { $0.layer = surface?.layer } }

    func setVisible(_ isVisible: Bool) {
        state.withLock { $0.isVisible = isVisible }
        if isVisible { invalidate() }
    }

    func change(_ body: (inout Orbit) -> Void) {
        state.withLock { if $0.orbit != nil { body(&$0.orbit!) } }
        invalidate()
    }

    /// Asks for a new image. Several requests before it is drawn count as one.
    func invalidate() {
        if !needsDrawing.exchange(true, ordering: .relaxed) { state.withLock { $0.redraw }?() }
    }

    /// Called on the engine's queue. False if there was nothing to draw.
    func draw(_ trainer: Trainer) throws -> Bool {
        guard needsDrawing.exchange(false, ordering: .relaxed) else { return false }
        let (orbit, layer, isVisible) = state.withLock { ($0.orbit, $0.layer, $0.isVisible) }
        // Waiting for a drawable of a hidden window would hold up training.
        guard let orbit, let layer, isVisible, layer.drawableSize.width >= 16, layer.drawableSize.height >= 16 else { return false }
        return try autoreleasepool {
            guard let drawable = layer.nextDrawable() else { return false }
            try trainer.draw(orbit.camera(width: drawable.texture.width, height: drawable.texture.height), to: drawable.texture)
            drawable.present()
            return true
        }
    }
}
