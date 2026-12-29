import Foundation
import GossamerCore
import Observation

/// Opens a saved splat to look at.
@available(iOS 18, *) @MainActor @Observable final class SplatViewer
{
    private(set) var state = State.opening
    @ObservationIgnored let viewport: Viewport
    @ObservationIgnored private let engine: SplatFileEngine

    init()
    {
        viewport = Viewport()
        engine = SplatFileEngine(viewport: viewport)
    }

    func open(_ file: URL)
    {
        engine.open(file, viewpoint: CaptureModel.viewpoint(of: file)) { [weak self] result in
            Task { @MainActor in self?.opened(result) }
        }
    }

    private func opened(_ result: Result<Int, any Error>)
    {
        switch result
        {
        case .success(let splats): state = .shown(splats: splats)
        case .failure(GossamerError.scene(let reason)): state = .failed(reason)
        case .failure(let error): state = .failed(error.localizedDescription)
        }
    }

    func close()
    {
        engine.close()
    }
}
