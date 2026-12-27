import Foundation
import GossamerCore
import Observation
import UIKit

/// Makes a splat of a take, on this phone.
@MainActor @Observable final class SplatMaker {
    enum Step: Equatable { case waiting, picking(Double), working(String, Double, remaining: Double), done(splats: Int), failed(String) }

    private(set) var step = Step.waiting
    private(set) var exported: URL?
    @ObservationIgnored let viewport = Viewport()
    @ObservationIgnored private var engine: SplatEngine?
    @ObservationIgnored private var picking: Task<Void, Never>?

    /// More photos would take minutes, and more memory than a phone has.
    private nonisolated static let frames = 80

    func start(_ movie: URL) {
        guard engine == nil, picking == nil else { return }
        UIApplication.shared.isIdleTimerDisabled = true
        step = .picking(0)
        picking = Task { [weak self] in
            let photos = await Self.photos(movie) { share in Task { @MainActor in if case .picking = self?.step { self?.step = .picking(share) } } }
            guard let self, !Task.isCancelled else { return }
            guard let photos else { finish(.failed("This movie can't be read.")); return }
            make(photos, movie)
        }
    }

    private nonisolated static func photos(_ movie: URL, _ progress: @escaping @Sendable (Double) -> Void) async -> [PhotoInfo]? {
        await withCheckedContinuation { next in
            DispatchQueue.global(qos: .userInitiated).async {
                let photos = PhotoInfo.collect([movie], frames: frames) { progress($0) }.photos
                next.resume(returning: photos.isEmpty ? nil : photos)
            }
        }
    }

    private func make(_ photos: [PhotoInfo], _ movie: URL) {
        let engine = SplatEngine(viewport: viewport)
        self.engine = engine
        engine.start(.photos(photos, .phone)) { [weak self] event in
            Task { @MainActor in
                guard let self, self.engine === engine else { return }
                switch event {
                case .progress(let p):
                    let title = switch SplatStep(rawValue: p.step) { case .findingCameras: "Finding cameras"; case .placingPhotos: "Placing photos"; default: "Training" }
                    self.step = .working(title, p.fraction, remaining: p.remaining)
                case .finished(let splats, _, _):
                    self.finish(.done(splats: splats))
                    self.export(movie)
                case .failed(let reason): self.finish(.failed(reason))
                default: break
                }
            }
        }
    }

    private func finish(_ step: Step) {
        self.step = step
        UIApplication.shared.isIdleTimerDisabled = false
    }

    /// Next to the movie, so that it can be shared and is not lost
    private func export(_ movie: URL) {
        let url = movie.deletingPathExtension().appendingPathExtension("ply")
        engine?.export(to: url) { [weak self] error in Task { @MainActor in if error == nil { self?.exported = url } } }
    }

    func stop() {
        picking?.cancel()
        engine?.stop()
        engine = nil
        UIApplication.shared.isIdleTimerDisabled = false
    }
}
