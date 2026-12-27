import Foundation
import GossamerCore
import Metal

private let movingUsage = """
usage: gossamer moving <movies> --model model [--start 0] [--length 2] [--rate 30] [--size 1920|full] [--output splats.trigsbin]
            [--steps 3000] [--density 0.5] [--degree 0-3] [--fade 0.997] [--depth 0.5] [--lidar off] [--seed 0] [--colors off] [--cameras cameras.json] [--hold-out n,...] [--score clip folder] [--train off]
Makes a moving splat of at least 3 movies of the same moment, whose cameras stand still. --start and --length are in seconds, from when
the last movie starts. --cameras saves the cameras. --hold-out leaves the nth movies out of training and compares them with renders;
they still help to find the cameras. --lidar off leaves out the depth
that Gossamer Capture recorded. --score compares renders with cameras that were held out.
"""

/// What cameras that were held out saw, for scoring.
private struct Clip: Decodable {
    struct View: Decodable { var name: String, heldOut: Bool, focal: [Float], rotation: [[Float]], translation: [Float] }
    var width, height: Int
    var times: [Double]
    var cameras: [View]

    func camera(_ v: View, _ frame: Int) -> Camera {
        func row(_ k: Int) -> SIMD3<Float> { SIMD3(v.rotation[k]) }
        var camera = Camera(rotation: (row(0), row(1), row(2)), translation: SIMD3(v.translation), focal: SIMD2(v.focal),
                            center: SIMD2(Float(width), Float(height)) / 2, width: width, height: height)
        camera.time = Float(times[frame])
        return camera
    }

    func photo(_ v: View, _ frame: Int, in folder: URL) throws -> Photo {
        let file = try FileHandle(forReadingFrom: folder.appending(path: v.name + ".rgba")), size = width * height * 4
        defer { try? file.close() }
        try file.seek(toOffset: UInt64(frame * size))
        guard let data = try file.read(upToCount: size), data.count == size else { throw GossamerError.scene("\(v.name) ends early") }
        return Photo(width: width, height: height, rgba: Array(data))
    }

    /// Mean PSNR of a few frames, of whoever moves and of everything
    static func score(_ trainer: Trainer, _ folder: URL) throws {
        let clip = try JSONDecoder().decode(Clip.self, from: Data(contentsOf: folder.appending(path: "clip.json")))
        // What each value of a render is in those photos, if they were made with other colors
        let curve = try? Data(contentsOf: folder.appending(path: "curve.bin"))
        for view in clip.cameras where view.heldOut {
            var scores: [(moving: Double, full: Double)] = []
            for frame in stride(from: 3, to: clip.times.count - 1, by: 6).flatMap({ [$0, $0 + 1] }) {
                try autoreleasepool {
                    let truth = try clip.photo(view, frame, in: folder), shown = try trainer.render(clip.camera(view, frame))
                    let render = curve.map { curve in Photo(width: shown.width, height: shown.height, rgba: shown.rgba.map { curve[Int($0)] }) } ?? shown
                    let mask = try Photo(contentsOf: folder.appending(path: "masks/\(view.name)_\(frame).png"))
                    scores.append((psnr(render, truth, stride(from: 0, to: mask.rgba.count, by: 4).map { mask.rgba[$0] > 127 }), psnr(render, truth)))
                }
            }
            let mean = (moving: scores.map(\.moving).reduce(0, +) / Double(scores.count), full: scores.map(\.full).reduce(0, +) / Double(scores.count))
            print(String(format: "\(view.name): performers %.2f dB, full frame %.2f dB", mean.moving, mean.full))
        }
    }

    /// Over the pixels in `mask`, or over all
    private static func psnr(_ a: Photo, _ b: Photo, _ mask: [Bool]? = nil) -> Double {
        var sum = 0, count = 0
        a.rgba.withUnsafeBufferPointer { a in b.rgba.withUnsafeBufferPointer { b in
            for i in 0..<b.count / 4 where mask.map({ $0[i] }) ?? true {
                for c in i * 4..<i * 4 + 3 { let d = Int(a[c]) - Int(b[c]); sum += d * d }
                count += 3
            }
        } }
        return 10 * log10(255 * 255 / max(Double(sum) / Double(max(count, 1)), 1e-3))
    }
}

func makeMovingSplat(_ arguments: [String]) throws {
    var arguments = arguments, values: [String: String] = [:], inputs: [URL] = []
    while let argument = arguments.first {
        arguments.removeFirst()
        if argument.hasPrefix("--") {
            guard ["--model", "--depth", "--lidar", "--start", "--length", "--rate", "--size", "--output", "--steps", "--density", "--degree", "--fade", "--seed", "--colors", "--cameras", "--hold-out", "--score", "--train"].contains(argument),
                  let value = arguments.first else { fail(movingUsage) }
            arguments.removeFirst()
            values[argument] = value
        } else { inputs.append(URL(fileURLWithPath: argument)) }
    }
    guard inputs.count >= 3, let model = values["--model"] else { fail(movingUsage) }
    var settings = MovieSettings()
    if let start = values["--start"].flatMap(Double.init) { settings.start = start }
    if let length = values["--length"].flatMap(Double.init) { settings.length = length }
    if let rate = values["--rate"].flatMap(Double.init) { settings.frameRate = rate }
    if let size = values["--size"] { settings.longestSide = size == "full" ? nil : Int(size) }
    if let steps = values["--steps"].flatMap(Int.init) { settings.training.steps = steps }
    if let density = values["--density"].flatMap(Double.init) { settings.training.density = density }
    if let degree = values["--degree"].flatMap(Int.init) { settings.training.degree = degree }
    if let fade = values["--fade"].flatMap(Float.init) { settings.training.fade = fade }
    if let depth = values["--depth"].flatMap(Float.init) { settings.training.depth = depth }
    if let seed = values["--seed"].flatMap(UInt64.init) { settings.training.seed = seed }
    if values["--lidar"] == "off" { settings.usesLidar = false }
    if values["--colors"] == "off" { settings.training.learnsCameras = false }

    let device = MTLCreateSystemDefaultDevice()!, start = Date(), movies = try MovieSet(inputs)
    print(String(format: "\(movies.movies.count) movies share %.1f s, lined up by \(movies.clock) in %.1f s: ", movies.length, Date().timeIntervalSince(start))
          + movies.starts.map { String(format: "%.4f", $0) }.joined(separator: " "))
    let job = try MovieJob(device: device, movies: movies, cameraModel: URL(fileURLWithPath: model), settings: settings)
    print(String(format: "%d frames at %.2f per second, estimated %.0f s", job.frameCount, job.frameRate, MovieJob.estimate(movies: movies, settings: settings)))
    let found = try job.findCameras()
    print(String(format: "cameras after %.1f s: %d points, median error %.2f px", Date().timeIntervalSince(start), found.points.count, found.medianError))
    for shot in found.shots {
        print("  \(inputs[shot.photo].path): \(shot.support) matches" + (found.doubt(shot) == nil ? "" : ", may be in the wrong place")
              + String(format: "; colors times %.3f %.3f %.3f", shot.gain.x, shot.gain.y, shot.gain.z))
    }
    if let path = values["--cameras"] {
        let shots = found.shots.map { s -> [String: Any] in
            let c = s.camera, r = c.rotation
            return ["movie": inputs[s.photo].path, "start": movies.starts[s.photo], "rotation": [r.0, r.1, r.2].map { [$0.x, $0.y, $0.z].map(Double.init) },
                    "translation": [c.translation.x, c.translation.y, c.translation.z].map(Double.init), "focal": [Double(c.focal.x), Double(c.focal.y)],
                    "center": [Double(c.center.x), Double(c.center.y)], "distortion": [Double(s.distortion.k1), Double(s.distortion.k2)], "support": s.support]
        }
        let points = found.points.map { p in [p.position.x, p.position.y, p.position.z].map(Double.init) + [p.color.x, p.color.y, p.color.z].map(Double.init) }
        try JSONSerialization.data(withJSONObject: ["cameras": shots, "points": points]).write(to: URL(fileURLWithPath: path))
    }
    if values["--train"] != "off" {
        let out = Set((values["--hold-out"] ?? "").split(separator: ",").compactMap { Int($0) }.map { $0 - 1 }), (trainer, held) = try job.makeTrainer(found, holdOut: out)
        print(String(format: "ready to train after %.1f s: %d splats, %d of them moving", Date().timeIntervalSince(start), trainer.splatCount, trainer.movingCount))
        try job.train(trainer)
        print(String(format: "done after %.1f s: %d splats, %d of them moving, GPU memory %.1f GB", Date().timeIntervalSince(start), trainer.splatCount, trainer.movingCount, Double(device.currentAllocatedSize) / 1e9))
        if let path = values["--output"] { try trainer.writeTrigsbin(to: URL(fileURLWithPath: path), frames: job.frameCount, frameRate: job.frameRate) }
        print(String(format: "frames used for training: PSNR %.2f dB", try trainer.photoMatch()))
        for movie in out.sorted() {
            let frames = held.filter { $0.movie == movie }, renders = try frames.map { try trainer.render($0.camera) }
            let quality = zip(renders, frames).map { ImageQuality($0, $1.image.photo) }, moving = zip(frames, renders).compactMap { $0.movingPSNR($1) }
            func mean(_ values: [Double]) -> Double { values.reduce(0, +) / Double(max(values.count, 1)) }
            print(String(format: "held-out movie \(movie + 1): performers %.2f dB, full frame %.2f dB, SSIM %.3f", mean(moving), mean(quality.map(\.psnr)), mean(quality.map(\.ssim))))
        }
        if let folder = values["--score"] { try Clip.score(trainer, URL(fileURLWithPath: folder)) }
    }
    job.log.forEach { print("  " + $0) }
    print(job.timings.map { String(format: "\($0.part) %.1f s", $0.seconds) }.joined(separator: ", "))
}
