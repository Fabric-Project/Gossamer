import Foundation
import Metal
import simd

/// Measures how well a splat from any trainer predicts photos it never saw. Every splat is drawn by the same renderer.
public final class SplatScorer {
    /// How a splat is meant to be drawn, which files do not say.
    public enum Filter: String, CaseIterable, Sendable {
        /// Widened by 0.1 square pixels and dimmed to match, as Gossamer and other antialiased trainers do.
        case antialiased
        /// Widened by 0.3 square pixels, as the original 3DGS does.
        case classic
    }

    public struct Score: Sendable {
        public var psnr, ssim: Double
        /// PSNR once each render's color channels are fitted to the photo's, by a gain and an offset each.
        public var matchedPSNR: Double
    }

    /// Where a splat's world is, compared with the cameras.
    public struct Placement: Sendable {
        /// Moves the cameras to the splat, without a change of scale.
        var move: Similarity
        /// What the splat was scaled by.
        public var scale: Float
        /// Mean PSNR of small renders of a few training photos, for this placement and the best with other axes.
        public var psnr, runnerUp: Double
        /// How far the axes are turned, in degrees.
        public var turn: Float { move.rotation.angle * 180 / .pi }
        /// A splat in the right place looks far more like the photos than one with its axes turned.
        public var isCertain: Bool { psnr >= 15 && psnr - runnerUp >= 3 }
    }

    private let gpu: GPU
    private let rasterizers: [Filter: Rasterizer]
    private let scene: ColmapScene

    public init(device: MTLDevice, scene: ColmapScene) throws {
        gpu = try GPU(device: device)
        rasterizers = [.antialiased: try Rasterizer(gpu: gpu), .classic: try Rasterizer(gpu: gpu, classic: true)]
        self.scene = scene
    }

    public final class LoadedSplat {
        let model: SplatModel
        /// Splats left out because they hold values that are not numbers.
        public let dropped: Int
        public var count: Int { model.count }
        init(_ model: SplatModel, dropped: Int) { (self.model, self.dropped) = (model, dropped) }

        func scale(by factor: Float) {
            let floats = model.geometry.contents().assumingMemoryBound(to: Float.self)
            for i in 0..<model.count {
                for k in 0..<3 {
                    floats[i * Splat.floatCount + k] *= factor
                    floats[i * Splat.floatCount + 3 + k] += log(factor)
                }
            }
        }
    }

    public func load(_ url: URL) throws -> LoadedSplat {
        let (model, dropped) = try SplatModel.read(ply: url, device: gpu.device)
        return LoadedSplat(model, dropped: dropped)
    }

    /// Finds how the splat's world lies, and scales the splat to the scene's size. `cameras` are the trainer's own, by photo name,
    /// if it did not keep the ones it was given. Whatever they say, all 24 ways to swap and flip the axes are compared, because
    /// apps differ in which way is up. Only training photos are looked at.
    public func place(_ splat: LoadedSplat, cameras: [String: Camera]? = nil) throws -> Placement {
        var base = Similarity(scale: 1, rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), translation: .zero), scale: Float = 1
        if let cameras {
            let pairs = scene.train.compactMap { view in cameras[view.url.lastPathComponent].map { (view.camera.position, $0.position) } }
            guard pairs.count >= 3 else { throw GossamerError.scene("only \(pairs.count) of the app's cameras match a training photo by name") }
            base = Similarity(moving: pairs.map(\.0), onto: pairs.map(\.1))
            guard base.scale > 0, base.scale.isFinite else { throw GossamerError.scene("the app's cameras are all in one place") }
            scale = 1 / base.scale
            splat.scale(by: scale)
            base = Similarity(scale: 1, rotation: base.rotation, translation: base.translation * scale)
        }
        let count = min(6, scene.train.count)
        let views = try (0..<count).map { k -> (Camera, Photo) in
            let view = scene.train[k * scene.train.count / count], photo = try Photo(contentsOf: view.url)
            let small = photo.shrunk(by: max(1, max(photo.width, photo.height) / 320))
            return (view.camera.resized(width: small.width, height: small.height), small)
        }
        let results = try Self.axisTurns.map { turn -> (Similarity, Double) in
            let move = Similarity(scale: 1, rotation: turn * base.rotation, translation: turn.act(base.translation))
            let total = try views.reduce(0.0) { sum, view in
                let camera = move.applied(to: view.0)
                return try sum + max(render(splat, camera, .classic).psnr(view.1), render(splat, camera, .antialiased).psnr(view.1))
            }
            return (move, total / Double(count))
        }.sorted { $0.1 > $1.1 }
        return Placement(move: results[0].0, scale: scale, psnr: results[0].1, runnerUp: results[1].1)
    }

    /// Scores every held-out photo, in the order of `scene.test`. `body` gets each render.
    public func score(_ splat: LoadedSplat, at placement: Placement, filter: Filter, _ body: (ColmapScene.View, Photo) throws -> Void = { _, _ in }) throws -> [Score] {
        let renders = try scene.test.map { try render(splat, placement.move.applied(to: $0.camera), filter) }
        for (view, image) in zip(scene.test, renders) { try body(view, image) }
        let urls = scene.test.map(\.url)
        return try concurrentMap(urls.count) { i in
            let photo = try Photo(contentsOf: urls[i]), quality = ImageQuality(renders[i], photo)
            return Score(psnr: quality.psnr, ssim: quality.ssim, matchedPSNR: renders[i].colorMatched(to: photo))
        }
    }

    func render(_ splat: LoadedSplat, _ camera: Camera, _ filter: Filter) throws -> Photo {
        gpu.resetTimings()
        let (_, image) = try rasterizers[filter]!.render(splat.model, camera: camera, degree: 3, settings: RenderSettings())
        return Photo(image, width: camera.width, height: camera.height)
    }

    /// The 24 rotations that map axes to axes. The first one is none.
    static let axisTurns: [simd_quatf] = {
        let axes: [SIMD3<Float>] = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]
        return axes.flatMap { x in axes.filter { simd_dot($0, x) == 0 }.map { simd_quatf(simd_float3x3(x, $0, simd_cross(x, $0))).normalized } }
    }()
}

extension Photo {
    /// Averages blocks of pixels.
    func shrunk(by factor: Int) -> Photo {
        let w = width / factor, h = height / factor
        var output = [UInt8](repeating: 255, count: w * h * 4)
        for y in 0..<h {
            for x in 0..<w {
                for c in 0..<3 {
                    var sum = 0
                    for v in 0..<factor { for u in 0..<factor { sum += Int(rgba[((y * factor + v) * width + x * factor + u) * 4 + c]) } }
                    output[(y * w + x) * 4 + c] = UInt8((sum + factor * factor / 2) / (factor * factor))
                }
            }
        }
        return Photo(width: w, height: h, rgba: output)
    }

    func psnr(_ other: Photo) -> Double {
        var squares = 0
        for i in 0..<width * height {
            for c in 0..<3 { let d = Int(rgba[i * 4 + c]) - Int(other.rgba[i * 4 + c]); squares += d * d }
        }
        return -10 * log10(max(Double(squares), 1e-9) / Double(3 * width * height) / (255 * 255))
    }

    /// PSNR after the gain and offset per color channel that suit `photo` best, so that a different exposure costs nothing.
    func colorMatched(to photo: Photo) -> Double {
        let n = Double(width * height)
        var squares = 0.0
        for c in 0..<3 {
            var x = 0.0, y = 0.0, xx = 0.0, yy = 0.0, xy = 0.0
            for i in 0..<width * height {
                let a = Double(rgba[i * 4 + c]) / 255, b = Double(photo.rgba[i * 4 + c]) / 255
                x += a; y += b; xx += a * a; yy += b * b; xy += a * b
            }
            let varX = xx - x * x / n, varY = yy - y * y / n, both = xy - x * y / n
            squares += varX > 0 ? varY - both * both / varX : varY
        }
        return -10 * log10(max(squares, 1e-12) / (3 * n))
    }
}

extension ColmapScene {
    /// The cameras of a COLMAP folder by photo name, without the photos. For cameras that an app found itself.
    public static func cameras(sparse: URL) throws -> [String: Camera] {
        let lenses = try readIntrinsics(sparse.appending(path: "cameras.bin"))
        return Dictionary(try readPoses(sparse.appending(path: "images.bin")).compactMap { pose in
            guard let lens = lenses[pose.camera] else { return nil }
            return ((pose.name as NSString).lastPathComponent, Camera(rotation: pose.rotation, translation: pose.translation, focal: SIMD2<Float>(lens.focal),
                center: SIMD2<Float>(lens.size / 2), width: Int(lens.size.x), height: Int(lens.size.y)))
        }, uniquingKeysWith: { first, _ in first })
    }
}
