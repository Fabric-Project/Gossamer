import Foundation
import GossamerCore
import Metal

/// Draws the splat of a file. All its work for the GPU is on a queue of its own.
@available(iOS 18, *) final class SplatFileEngine: @unchecked Sendable
{
    private let queue = DispatchQueue(label: "graphics.fabric.gossamer.file", qos: .userInitiated)
    private let viewport: Viewport
    private var trainer: Trainer? // Only used on `queue`

    init(viewport: Viewport)
    {
        self.viewport = viewport
    }

    /// Tells how many splats there are. `viewpoint` is a file with an `Orbit`, which splats of older versions lack.
    func open(_ file: URL, viewpoint: URL, done: @escaping @Sendable (Result<Int, any Error>) -> Void)
    {
        queue.async { [self] in
            done(Result { try load(file, viewpoint) })
        }
    }

    private func load(_ file: URL, _ viewpoint: URL) throws -> Int
    {
        guard let device = MTLCreateSystemDefaultDevice() else
        {
            throw GossamerError.unsupportedDevice("no Metal device")
        }
        let trainer = try Trainer(device: device, splatFile: file)
        self.trainer = trainer
        let saved = (try? Data(contentsOf: viewpoint)).flatMap { try? JSONDecoder().decode(Orbit.self, from: $0) }
        viewport.clear()
        viewport.showSplat(from: saved ?? trainer.outside) { [weak self] in self?.redraw() }
        return trainer.splatCount
    }

    private func redraw()
    {
        queue.async { [self] in
            if let trainer
            {
                _ = try? viewport.draw(trainer)
            }
        }
    }

    func close()
    {
        queue.async { [self] in
            trainer = nil
            viewport.clear()
        }
    }
}
