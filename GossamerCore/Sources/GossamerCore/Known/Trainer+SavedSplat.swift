import Foundation
import Metal

extension Trainer
{
    /// Only to show and export a saved splat, which takes no photos.
    public convenience init(device: MTLDevice, saved: SavedSplat, in folder: URL, origin: Placement?) throws
    {
        var options = TrainingOptions()
        options.degree = saved.degree
        try self.init(gpu: try GPU(device: device), photos: [], splats: [], motion: nil, options: options)
        try restore(saved, from: folder)
        self.origin = origin
    }

    /// Whether it can go on training
    public var hasPhotos: Bool { photoCount > 0 }

    /// Puts a saved splat in place of the one it began with. If it has photos, they must be those that the splat was trained on.
    public func restore(_ saved: SavedSplat, from folder: URL) throws
    {
        let name = folder.lastPathComponent
        let data = try Data(contentsOf: folder.appending(path: SavedSplat.fileName), options: .mappedIfSafe)
        guard saved.count > 0, data.count == saved.count * SavedSplat.bytesPerSplat, saved.look?.isWhole != false else
        {
            throw GossamerError.scene("the splat in \(name) is damaged")
        }
        guard !hasPhotos || saved.look.map({ $0.photos == cameras?.photos && $0.lenses == cameras?.lenses }) ?? (cameras == nil) else
        {
            throw GossamerError.scene("the photos are not the same as when \(name) was saved")
        }
        let sizes = [Splat.floatCount, SplatModel.restCount, Motion.floatCount].map { $0 * saved.count }
        let parts = data.withUnsafeBytes { bytes in
            let floats = bytes.bindMemory(to: Float.self)
            return [0, sizes[0], sizes[0] + sizes[1]].enumerated().map { Array(floats[$1..<$1 + sizes[$0]]) }
        }
        let motion = parts[2].withUnsafeBufferPointer { floats in
            (0..<saved.count).map { Motion(at: floats.baseAddress! + $0 * Motion.floatCount) }
        }
        try replace(
            TrainingState(
                device: gpu.device, geometry: parts[0], rest: parts[1], motion: motion.allSatisfy(\.isStill) ? nil : motion, step: 0),
            cameras: saved.look.map { try PPISP(gpu: gpu, learned: $0) })
    }

    /// What goes into a project besides the splats
    public func saved(_ results: SavedSplat.Results, clip: SavedSplat.Clip? = nil) -> SavedSplat
    {
        SavedSplat(count: splatCount, degree: min(max(options.degree, 0), 3), look: cameras?.learned, clip: clip, results: results)
    }

    func writeSplats(to folder: URL) throws
    {
        let url = folder.appending(path: SavedSplat.fileName)
        try Data().write(to: url)
        let file = try FileHandle(forWritingTo: url)
        defer { try? file.close() }
        let model = state.model
        func write(_ buffer: MTLBuffer, _ floats: Int) throws
        {
            try file.write(contentsOf: Data(bytesNoCopy: buffer.contents(), count: model.count * floats * 4, deallocator: .none))
        }
        try write(model.geometry, Splat.floatCount)
        let piece = 1 << 16
        for first in stride(from: 0, to: model.count, by: piece)
        {
            let harmonics = model.harmonics(first..<min(first + piece, model.count))
            try harmonics.withUnsafeBytes { try file.write(contentsOf: Data($0)) }
        }
        try write(model.motion, Motion.floatCount)
    }
}
