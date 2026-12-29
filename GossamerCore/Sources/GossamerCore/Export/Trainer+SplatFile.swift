import Foundation
import Metal
import simd

extension Trainer
{
    /// Only to show the splat of a .ply file that Gossamer wrote, which takes no photos.
    public convenience init(device: MTLDevice, splatFile: URL) throws
    {
        let file = try SplatFileReader(url: splatFile)
        var options = TrainingOptions()
        options.degree = file.degree
        try self.init(gpu: try GPU(device: device), photos: [], splats: [], motion: nil, options: options)
        try replace(
            TrainingState(device: gpu.device, geometry: file.geometry(), rest: file.harmonics(), motion: nil, step: 0), cameras: nil)
    }

    /// A viewpoint that sees most of the splat, for when nothing tells where its cameras were
    public var outside: Orbit
    {
        let floats = state.model.geometry.contents().assumingMemoryBound(to: Float.self)
        let step = max(state.model.count / 10_000, 1)
        let places = stride(from: 0, to: state.model.count, by: step).map { splat in
            let place = floats + splat * Splat.floatCount
            return SIMD3(place[0], place[1], place[2])
        }
        return Orbit(around: places)
    }
}
