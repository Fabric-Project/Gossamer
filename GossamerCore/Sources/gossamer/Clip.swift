import Foundation
import GossamerCore
import Metal

/// What cameras that were held out saw, for scoring.
struct Clip: Decodable
{
    var width, height: Int
    var times: [Double]
    var cameras: [View]

    func camera(_ v: View, _ frame: Int) -> Camera
    {
        func row(_ k: Int) -> SIMD3<Float>
        {
            SIMD3(v.rotation[k])
        }
        var camera = Camera(
            rotation: (row(0), row(1), row(2)), translation: SIMD3(v.translation), focal: SIMD2(v.focal),
            center: SIMD2(Float(width), Float(height)) / 2, width: width, height: height)
        camera.time = Float(times[frame])
        return camera
    }

    func photo(_ v: View, _ frame: Int, in folder: URL) throws -> Photo
    {
        let file = try FileHandle(forReadingFrom: folder.appending(path: v.name + ".rgba"))
        let size = width * height * 4
        defer { try? file.close() }
        try file.seek(toOffset: UInt64(frame * size))
        guard let data = try file.read(upToCount: size), data.count == size else
        {
            throw GossamerError.scene("\(v.name) ends early")
        }
        return Photo(width: width, height: height, rgba: Array(data))
    }

    /// Mean PSNR of a few frames, of whoever moves and of everything
    static func score(_ trainer: Trainer, _ folder: URL) throws
    {
        let clip = try JSONDecoder().decode(Clip.self, from: Data(contentsOf: folder.appending(path: "clip.json")))
        // What each value of a render is in those photos, if they were made with other colors
        let curve = try? Data(contentsOf: folder.appending(path: "curve.bin"))
        for view in clip.cameras where view.heldOut
        {
            var scores: [(moving: Double, full: Double)] = []
            for frame in stride(from: 3, to: clip.times.count - 1, by: 6).flatMap({ [$0, $0 + 1] })
            {
                try autoreleasepool {
                    let truth = try clip.photo(view, frame, in: folder)
                    let shown = try trainer.render(clip.camera(view, frame))
                    let render =
                        curve.map { curve in Photo(width: shown.width, height: shown.height, rgba: shown.rgba.map { curve[Int($0)] }) }
                        ?? shown
                    let mask = try Photo(contentsOf: folder.appending(path: "masks/\(view.name)_\(frame).png"))
                    scores.append(
                        (psnr(render, truth, stride(from: 0, to: mask.rgba.count, by: 4).map { mask.rgba[$0] > 127 }), psnr(render, truth)))
                }
            }
            let mean = (
                moving: scores.map(\.moving).reduce(0, +) / Double(scores.count),
                full: scores.map(\.full).reduce(0, +) / Double(scores.count)
            )
            print(String(format: "\(view.name): performers %.2f dB, full frame %.2f dB", mean.moving, mean.full))
        }
    }

    /// Over the pixels in `mask`, or over all
    private static func psnr(_ a: Photo, _ b: Photo, _ mask: [Bool]? = nil) -> Double
    {
        var sum = 0
        var count = 0
        a.rgba.withUnsafeBufferPointer { a in
            b.rgba.withUnsafeBufferPointer { b in
                for i in 0..<b.count / 4 where mask.map({ $0[i] }) ?? true
                {
                    for c in i * 4..<i * 4 + 3
                    {
                        let d = Int(a[c]) - Int(b[c])
                        sum += d * d
                    }
                    count += 3
                }
            }
        }
        return 10 * log10(255 * 255 / max(Double(sum) / Double(max(count, 1)), 1e-3))
    }
}
