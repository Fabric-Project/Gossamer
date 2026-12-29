import Foundation
import GossamerCore
import Metal

// Prepares benchmark scenes for other splat trainers, and scores the .ply files they export on photos they never saw.

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

let usage = """
    usage:
      gossamer-score prepare <COLMAP scene> <new folder> [--images images]
          Makes a set: all-photos (for timing) and training-photos (every 8th photo left out, for quality).
      gossamer-score <set> Name=splat.ply ... [--cameras Name=folder] [--renders folder] [--csv file]
          Scores splats trained on training-photos. --cameras is for an app that found its own cameras: the folder with
          the cameras.bin and images.bin it exported.
    """
var plain: [String] = [], values: [String: [String]] = [:]
var arguments = Array(CommandLine.arguments.dropFirst())
while let argument = arguments.first {
    arguments.removeFirst()
    if argument.hasPrefix("--") {
        guard ["--images", "--cameras", "--renders", "--csv"].contains(argument), let value = arguments.first else { fail(usage) }
        arguments.removeFirst()
        values[argument, default: []].append(value)
    } else { plain.append(argument) }
}
func named(_ text: String) -> (name: String, url: URL) {
    guard let split = text.firstIndex(of: "="), split > text.startIndex else { fail("\(text): expected Name=path\n\(usage)") }
    return (String(text[..<split]), URL(fileURLWithPath: String(text[text.index(after: split)...])))
}

do {
    if plain.first == "prepare" {
        guard plain.count == 3 else { fail(usage) }
        let output = URL(fileURLWithPath: plain[2])
        let counts = try BenchmarkSet.write(scene: URL(fileURLWithPath: plain[1]), images: values["--images"]?.last ?? "images", to: output)
        print("\(output.path): \(BenchmarkSet.all) has \(counts.all) photos, \(BenchmarkSet.training) \(counts.training)")
        exit(0)
    }
    guard plain.count >= 2 else { fail(usage) }
    let scene = try ColmapScene(folder: URL(fileURLWithPath: plain[0]).appending(path: BenchmarkSet.all), images: "images")
    let cameras = Dictionary((values["--cameras"] ?? []).map(named).map { ($0.name, $0.url) }, uniquingKeysWith: { $1 })
    let splats = plain.dropFirst().map(named)
    guard Set(splats.map(\.name)).count == splats.count else { fail("two splats have the same name") }
    if let unknown = cameras.keys.first(where: { name in !splats.contains { $0.name == name } }) { fail("--cameras \(unknown): no splat has that name") }
    guard let device = MTLCreateSystemDefaultDevice() else { fail("no GPU") }
    let scorer = try SplatScorer(device: device, scene: scene)

    var rows: [String] = [], csv = ["app,filter,psnr,color_matched_psnr,ssim,splats,megabytes"], failed = false
    for (name, url) in splats {
        do {
            let splat = try scorer.load(url)
            let placement = try scorer.place(splat, cameras: cameras[name].map { try ColmapScene.cameras(sparse: $0) })
            print("\(name): " + String(format: "%d splats, %.1f dB on small training photos (next best axes %.1f dB), axes turned %.0f degrees, scaled %.3gx",
                         splat.count, placement.psnr, placement.runnerUp, placement.turn, placement.scale))
            if splat.dropped > 0 { print("\(name): left out \(splat.dropped) splats with values that are not numbers") }
            guard placement.isCertain else {
                throw GossamerError.scene("cannot tell how this splat lines up with the photos, so it gets no score. If the app found its own cameras, "
                    + "export them in COLMAP's format and pass --cameras \(name)=folder")
            }
            let bytes = try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int ?? 0
            for filter in SplatScorer.Filter.allCases {
                let folder = values["--renders"].map { URL(fileURLWithPath: $0.last!).appending(path: name).appending(path: filter.rawValue) }
                if let folder { try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true) }
                let scores = try scorer.score(splat, at: placement, filter: filter) { view, image in
                    if let folder { try image.writePNG(to: folder.appending(path: view.url.deletingPathExtension().lastPathComponent + ".png")) }
                }
                func mean(_ value: (SplatScorer.Score) -> Double) -> Double { scores.map(value).reduce(0, +) / Double(scores.count) }
                let (psnr, matched, ssim) = (mean(\.psnr), mean(\.matchedPSNR), mean(\.ssim))
                rows.append("| \(name) | \(filter.rawValue) |" + String(format: " %.2f | %.2f | %.3f | %.2fM | %d |", psnr, matched, ssim, Double(splat.count) / 1e6, bytes / 1_000_000))
                csv.append("\"\(name.replacingOccurrences(of: "\"", with: "\"\""))\",\(filter.rawValue),\(psnr),\(matched),\(ssim),\(splat.count),\(Double(bytes) / 1e6)")
            }
        } catch {
            failed = true
            FileHandle.standardError.write(Data("\(name): \(error.localizedDescription)\n".utf8))
        }
    }
    if !rows.isEmpty {
        print("\n\(scene.test.count) held-out photos\n\n| App | Drawn | PSNR | Color-matched PSNR | SSIM | Splats | MB |\n|---|---|---|---|---|---|---|\n" + rows.joined(separator: "\n"))
        if let path = values["--csv"]?.last { try (csv.joined(separator: "\n") + "\n").write(toFile: path, atomically: true, encoding: .utf8) }
    }
    exit(failed ? 1 : 0)
} catch {
    fail(error.localizedDescription)
}
