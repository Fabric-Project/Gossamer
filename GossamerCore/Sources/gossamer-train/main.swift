import Foundation
import GossamerCore
import Metal

// Trains on a COLMAP scene, then compares renders of the held-out photos with the real ones.

func fail(_ message: String) -> Never
{
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

let usage =
    "usage: gossamer-train <scene folder> [--images images] [--dssim 1] [--coverage 0.7] [--seed 0] [--ppisp 1] [--output splats.ply] [--renders folder] [--profile 1] [--sparse folder with .bin files] [--degree 3] [--splats count] [--steps 1000] [--density 0.5] [--adjust 1] [--align 1] [--dropout 0-0.9] [--every n, to train on fewer photos]"
var arguments = Array(CommandLine.arguments.dropFirst())
var values: [String: String] = [:]
var folder: String?
while let argument = arguments.first
{
    arguments.removeFirst()
    if argument.hasPrefix("--")
    {
        guard
            [
                "--images", "--dssim", "--coverage", "--seed", "--ppisp", "--output", "--renders", "--profile", "--sparse", "--degree",
                "--splats", "--steps", "--density", "--adjust", "--align", "--dropout", "--every"
            ].contains(argument), let value = arguments.first
        else
        {
            fail(usage)
        }
        arguments.removeFirst()
        values[argument] = value
    }
    else
    {
        folder = argument
    }
}
@MainActor func number(_ name: String, _ fallback: Float) -> Float
{
    guard let text = values[name] else
    {
        return fallback
    }
    guard let value = Float(text) else
    {
        fail("\(name) needs a number\n\(usage)")
    }
    return value
}
guard let folder else
{
    fail(usage)
}
var options = TrainingOptions()
options.loss.dssim = number("--dssim", 1)
options.loss.l1 = 1 - options.loss.dssim
options.coverage = number("--coverage", 0.7)
options.seed = UInt64(number("--seed", 0))
options.learnsCameras = number("--ppisp", 0) != 0
options.degree = Int(number("--degree", 3))
options.adjustsCameras = number("--adjust", 0) != 0
options.dropout = values["--dropout"].map { _ in number("--dropout", 0) }
options.steps = Int(number("--steps", 1000))
options.density = Double(number("--density", 0.5))
if values["--splats"] != nil
{
    options.splats = max(Int(number("--splats", 0)), 1)
}

do
{
    var clock = Date()
    func lap() -> Double
    {
        defer { clock = Date() }
        return Date().timeIntervalSince(clock)
    }
    var scene = try ColmapScene(
        folder: URL(fileURLWithPath: folder), images: values["--images"] ?? "images",
        sparse: values["--sparse"].map { URL(fileURLWithPath: $0) })
    scene.thin(to: max(Int(number("--every", 1)), 1))
    let trainer = try Trainer(device: MTLCreateSystemDefaultDevice()!, scene: scene, options: options)
    print(String(format: "loaded %d photos and %d points in %.1f s", scene.train.count, scene.points.count, lap()))
    var before: [String: Double] = [:]
    try trainer.train(profile: values["--profile"] != nil) { p in
        if values["--profile"] != nil, [200, 400, 600, 800, 999].contains(p.iteration)
        {
            let now = trainer.stageMilliseconds
            let spent = now.merging(before) { total, earlier in total - earlier }.sorted { $0.value > $1.value }
            print("GPU ms since the last report: " + spent.map { "\($0.key) \(Int($0.value))" }.joined(separator: ", "))
            before = now
        }
        if p.iteration % 100 == 0 || p.iteration == p.iterations - 1
        {
            print(String(format: "%4d  %8d splats  %6.1f s", p.iteration, p.splatCount, p.seconds))
        }
    }
    print(
        String(format: "trained in %.1f s, GPU memory %.1f GB", lap(), Double(MTLCreateSystemDefaultDevice()!.currentAllocatedSize) / 1e9))
    if let path = values["--output"]
    {
        try trainer.write(to: URL(fileURLWithPath: path))
        print(String(format: "saved \(path) in %.1f s", lap()))
    }
    let lenses = try scene.test.map { try trainer.lens(of: $0.url) }
    try trainer.learnControllers()
    let renders = try zip(scene.test, lenses).map { try trainer.render($0.camera, lens: $1) }
    if let path = values["--renders"]
    {
        let directory = URL(fileURLWithPath: path)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        for (view, render) in zip(scene.test, renders)
        {
            try render.writePNG(to: directory.appending(path: view.url.deletingPathExtension().lastPathComponent + ".png"))
        }
        _ = lap()
    }
    let quality = try concurrentQuality(scene.test.map(\.url), renders)
    let count = Double(quality.count)
    print(
        String(
            format: "%d held-out photos: PSNR %.2f dB, SSIM %.3f  (%.1f s)", quality.count,
            quality.reduce(0) { $0 + $1.psnr } / count, quality.reduce(0) { $0 + $1.ssim } / count, lap()))
    if values["--align"] != nil
    {
        let photos = try scene.test.map { try Photo(contentsOf: $0.url) }
        let aligned = try zip(scene.test, photos).map { view, photo in
            try trainer.render(trainer.align(photo, view.camera, steps: 100)).matchingColors(of: photo)
        }
        let fitted = zip(aligned, photos).map { ImageQuality($0, $1) }
        let (psnr, ssim) = (fitted.reduce(0) { $0 + $1.psnr } / count, fitted.reduce(0) { $0 + $1.ssim } / count)
        print(String(format: "aligned: PSNR %.2f dB, SSIM %.3f  (%.1f s)", psnr, ssim, lap()))
    }
}
catch
{
    fail("\(error)")
}

func concurrentQuality(_ urls: [URL], _ renders: [Photo]) throws -> [ImageQuality]
{
    let lock = NSLock()
    nonisolated(unsafe) var results: [ImageQuality?] = Array(repeating: nil, count: urls.count)
    DispatchQueue.concurrentPerform(iterations: urls.count) { i in
        guard let photo = try? Photo(contentsOf: urls[i]) else
        {
            return
        }
        let quality = ImageQuality(renders[i], photo)
        lock.withLock { results[i] = quality }
    }
    return results.compactMap { $0 }
}
