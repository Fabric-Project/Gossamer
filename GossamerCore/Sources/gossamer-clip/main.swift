import Foundation
import GossamerCore
import Metal

// `cameras` finds the cameras of some movies. Otherwise trains on a clip whose frames, cameras and starting points the 4D prototype
// prepared, and compares renders with cameras that were held out. Only here until Gossamer prepares all that from the movies.

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

if CommandLine.arguments.dropFirst().first == "cameras" { // <model> <output.json> <movies...>
    do {
        let a = CommandLine.arguments, start = Date(), movies = try MovieSet(a[4...].map { URL(fileURLWithPath: $0) })
        print("\(movies.clock), starts \(movies.starts.map { String(format: "%.4f", $0) }), \(movies.length) s", Date().timeIntervalSince(start))
        let finder = try CameraFinder(device: MTLCreateSystemDefaultDevice()!, model: URL(fileURLWithPath: a[2]))
        do {
            let found = try finder.find(movies)
            print("\(found.points.count) points, median error \(found.medianError) px")
            for shot in found.shots where found.doubt(shot) != nil {
                print("\(a[4 + shot.photo]) may be in the wrong place: only \(shot.support) matches")
            }
            let shots = found.shots.map { s -> [String: Any] in
                let c = s.camera, r = c.rotation
                return ["movie": a[4 + s.photo], "start": movies.starts[s.photo], "rotation": [r.0, r.1, r.2].map { [$0.x, $0.y, $0.z].map(Double.init) },
                        "translation": [c.translation.x, c.translation.y, c.translation.z].map(Double.init), "focal": [Double(c.focal.x), Double(c.focal.y)],
                        "center": [Double(c.center.x), Double(c.center.y)], "distortion": [Double(s.distortion.k1), Double(s.distortion.k2)], "support": s.support]
            }
            let points = found.points.map { p in [p.position.x, p.position.y, p.position.z].map(Double.init) + [p.color.x, p.color.y, p.color.z].map(Double.init) }
            try JSONSerialization.data(withJSONObject: ["cameras": shots, "points": points]).write(to: URL(fileURLWithPath: a[3]))
        } catch { print("failed: \(error)") }
        finder.log.forEach { print($0) }
        print(finder.timings.map { String(format: "\($0.part) %.2f s", $0.seconds) }.joined(separator: ", "))
    } catch { fail("\(error)") }
    exit(0)
}

let usage = "usage: gossamer-clip <clip folder> --cameras set --points set [--stretch 3] [--fade 0.997] [--seed 0] [--output splats.trigsbin]"
var arguments = Array(CommandLine.arguments.dropFirst()), values: [String: String] = [:], folder: URL?
while let argument = arguments.first {
    arguments.removeFirst()
    if argument.hasPrefix("--") {
        guard ["--cameras", "--points", "--stretch", "--fade", "--seed", "--output"].contains(argument), let value = arguments.first else { fail(usage) }
        arguments.removeFirst()
        values[argument] = value
    } else { folder = URL(fileURLWithPath: argument) }
}
guard let folder, let set = values["--cameras"], let start = values["--points"], let stretch = Int(values["--stretch"] ?? "3"),
      let fade = Float(values["--fade"] ?? "0.997"), let seed = UInt64(values["--seed"] ?? "0") else { fail(usage) }

struct Clip: Decodable {
    struct View: Decodable { var name: String, heldOut: Bool, focal: [Float], rotation: [[Float]], translation: [Float] }
    var width, height: Int
    var times: [Double], frameRate, keyInterval: Double
    var cameras: [View]
    var subsets: [String: [String]]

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
}

/// PSNR over the pixels in `mask`, or over all.
func psnr(_ a: Photo, _ b: Photo, _ mask: [Bool]? = nil) -> Double {
    var sum = 0, count = 0
    a.rgba.withUnsafeBufferPointer { a in b.rgba.withUnsafeBufferPointer { b in
        for i in 0..<b.count / 4 where mask.map({ $0[i] }) ?? true {
            for c in i * 4..<i * 4 + 3 { let d = Int(a[c]) - Int(b[c]); sum += d * d }
            count += 3
        }
    } }
    return 10 * log10(255 * 255 / max(Double(sum) / Double(max(count, 1)), 1e-3))
}
func mean(_ values: [Double]) -> Double { values.reduce(0, +) / Double(max(values.count, 1)) }

do {
    var clock = Date()
    func lap() -> Double { defer { clock = Date() }; return Date().timeIntervalSince(clock) }
    let clip = try JSONDecoder().decode(Clip.self, from: Data(contentsOf: folder.appending(path: "clip.json")))
    guard let names = clip.subsets[set] else { fail("The clip has no cameras \(set)") }
    let floats = try Data(contentsOf: folder.appending(path: "points_\(start).bin")).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    let points = stride(from: 0, to: floats.count - 6, by: 7).map { i -> MovingScene.Point in
        let position = SIMD3<Float>(floats[i], floats[i + 1], floats[i + 2]), color = SIMD3<Float>(floats[i + 3], floats[i + 4], floats[i + 5])
        return MovingScene.Point(position: position, color: SIMD3<UInt8>(clamping: SIMD3<Int>(color)), time: floats[i + 6] < 0 ? nil : floats[i + 6])
    }
    let scene = MovingScene(points: points, pointInterval: Float(clip.keyInterval), frameCount: clip.times.count, frameRate: clip.frameRate)
    var options = TrainingOptions()
    (options.stretch, options.fade, options.seed) = (stretch, fade, seed)
    let views = clip.cameras.filter { !$0.heldOut && names.contains($0.name) }, frames = clip.times.count
    let trainer = try Trainer(device: MTLCreateSystemDefaultDevice()!, scene: scene, photos: views.count * frames, options: options) { i in
        (try clip.photo(views[i / frames], i % frames, in: folder), clip.camera(views[i / frames], i % frames))
    }
    print(String(format: "loaded %d frames from %d cameras, %d splats (%d moving) in %.1f s", frames, views.count, trainer.splatCount, trainer.movingCount, lap()))
    try trainer.train()
    print(String(format: "trained in %.1f s, %d splats (%d moving), photo match %.2f dB", lap(), trainer.splatCount, trainer.movingCount, try trainer.photoMatch()))
    if let path = values["--output"] { try trainer.writeTrigsbin(to: URL(fileURLWithPath: path), frames: frames, frameRate: clip.frameRate) }

    for view in clip.cameras where view.heldOut {
        var full: [Double] = [], moving: [Double] = []
        for frame in stride(from: 3, to: frames - 1, by: 6).flatMap({ [$0, $0 + 1] }) {
            try autoreleasepool {
                let truth = try clip.photo(view, frame, in: folder), render = try trainer.render(clip.camera(view, frame))
                let mask = try Photo(contentsOf: folder.appending(path: "masks/\(view.name)_\(frame).png"))
                full.append(psnr(render, truth))
                moving.append(psnr(render, truth, stride(from: 0, to: mask.rgba.count, by: 4).map { mask.rgba[$0] > 127 }))
            }
        }
        print(String(format: "\(view.name): performers %.2f dB, full frame %.2f dB", mean(moving), mean(full)))
    }
} catch { fail("\(error)") }
