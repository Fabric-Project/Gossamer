import Foundation
import GossamerCore
import Metal

// Turns photos into a splat, like the app does.

func fail(_ message: String) -> Never
{
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}
let usage = """
    usage: gossamer <photos, movies or folders> --model model [--size 1600|full] [--output splats.ply] [--limit photos]
                [--hold-out 8] [--dssim 1] [--coverage 0.7] [--colmap scene folder] [--images images] [--cameras folder] [--colors off]
                [--matches fast|balanced|high] [--retries 0|1|2] [--steps count] [--train off] [--lens automatic|normal|fisheye|360]
                [--frames count] [--degree 0|1|2|3] [--splats count] [--density 0.5] [--lidar off] [--search off] [--motion off] [--poses off] [--phone on]
                [--use-cameras folder] [--refine steps]
    --hold-out leaves every nth photo out of training and compares it with a render. --colmap compares the cameras with COLMAP's.
    --cameras saves the cameras in COLMAP's format, and --use-cameras takes them from such a folder instead of looking for them. --refine goes
    on with the finished splat for some more steps. --matches is how many details are compared to find the cameras, and
    --retries how often photos that could not be tied to the rest are placed again. --steps is how long to train, 4 per photo if not given.
    --frames is how many to take of a movie, --degree how much colors may depend on the direction, --splats how many to aim for,
    and --density 0 to 1 a quarter to four times as many as the photos ask for.
    --search off starts only from points that matching found, without those on which nearby photos agree.
    --lidar off leaves out the depth that Gossamer Capture recorded. --motion off does the same for how the phone moved,
    and --poses off for where it was, which asks the network instead. --phone on uses the settings of the iPhone app.
    --lens tells what took the photos, if Gossamer doesn't see it itself. --colors off doesn't correct exposure, white balance, vignetting and tone curve.
    "gossamer moving" makes a moving splat from a few movies of the same moment.
    """
var arguments = Array(CommandLine.arguments.dropFirst())
if arguments.first == "dump-network"
{ // For Scripts/check-vggt-mu.py
    guard arguments.count >= 6 else
    {
        fail("usage: gossamer dump-network <vggt-mu weights> <target folder> full|half <photo> <photo> ...")
    }
    do
    {
        let device = MTLCreateSystemDefaultDevice()!
        let photos = try PhotoSet(arguments[4...].map { try PhotoInfo(URL(fileURLWithPath: $0)) }, device: device)
        try VGGTMu.dump(
            photos, device: device, weights: URL(fileURLWithPath: arguments[1]), precision: arguments[3] == "full" ? .full : .half,
            to: URL(fileURLWithPath: arguments[2]))
    }
    catch
    {
        fail("\(error)")
    }
    exit(0)
}
if arguments.first == "moving"
{
    do
    {
        try makeMovingSplat(Array(arguments.dropFirst()))
    }
    catch
    {
        fail("\(error)")
    }
    exit(0)
}
var values: [String: String] = [:]
var inputs: [URL] = []
while let argument = arguments.first
{
    arguments.removeFirst()
    if argument.hasPrefix("--")
    {
        guard
            [
                "--model", "--size", "--output", "--limit", "--hold-out", "--dssim", "--coverage", "--colmap", "--images", "--cameras",
                "--colors", "--matches", "--retries", "--steps", "--density", "--train", "--lens", "--frames", "--degree", "--splats",
                "--lidar", "--search", "--motion", "--poses", "--phone", "--use-cameras", "--refine"
            ].contains(argument),
            let value = arguments.first
        else
        {
            fail(usage)
        }
        arguments.removeFirst()
        values[argument] = value
    }
    else
    {
        inputs.append(URL(fileURLWithPath: argument))
    }
}
@MainActor func count(_ name: String, _ allowed: some RangeExpression<Int>) -> Int?
{
    guard let text = values[name] else
    {
        return nil
    }
    guard let value = Int(text), allowed.contains(value) else
    {
        fail(usage)
    }
    return value
}
guard !inputs.isEmpty, let model = values["--model"] else
{
    fail(usage)
}

do
{
    let device = MTLCreateSystemDefaultDevice()!
    let start = Date()
    guard let lens = LensKind(rawValue: values["--lens"] ?? "automatic") else
    {
        fail(usage)
    }
    var (photos, unreadable) = PhotoInfo.collect(inputs, lens: lens, frames: count("--frames", 1...))
    unreadable.forEach { print("\($0) can't be read") }
    if let limit = values["--limit"].flatMap(Int.init), limit < photos.count
    {
        photos = (0..<limit).map { photos[$0 * photos.count / limit] }
    }
    guard [nil, "on"].contains(values["--phone"]) else
    {
        fail(usage)
    }
    var settings = values["--phone"] == nil ? SplatSettings() : .phone
    if let degree = count("--degree", 0...3)
    {
        settings.training.degree = degree
    }
    if let splats = count("--splats", 1...)
    {
        settings.training.splats = splats
    }
    let holdOutInterval = count("--hold-out", 2...)
    if let size = values["--size"]
    {
        settings.longestSide = size == "full" ? nil : Int(size)
    }
    if let share = values["--dssim"].flatMap(Float.init)
    {
        settings.training.loss.dssim = share
        settings.training.loss.l1 = 1 - share
    }
    if let coverage = values["--coverage"].flatMap(Float.init)
    {
        settings.training.coverage = coverage
    }
    if let name = values["--colors"]
    {
        guard name == "off" else
        {
            fail(usage)
        }
        settings.training.learnsCameras = false
    }
    if let name = values["--search"]
    {
        guard name == "off" else
        {
            fail(usage)
        }
        settings.searchesDepth = false
    }
    if let name = values["--lidar"]
    {
        guard name == "off" else
        {
            fail(usage)
        }
        settings.usesLidar = false
    }
    if let name = values["--motion"]
    {
        guard name == "off" else
        {
            fail(usage)
        }
        settings.usesMotion = false
    }
    if let name = values["--poses"]
    {
        guard name == "off" else
        {
            fail(usage)
        }
        settings.usesPoses = false
    }
    if let name = values["--matches"]
    {
        guard let matches = MatchCount(rawValue: name) else
        {
            fail(usage)
        }
        settings.matches = matches
    }
    settings.training.steps = count("--steps", 1000...) ?? TrainingOptions.steps(photos: photos.count)
    if let text = values["--density"]
    {
        guard let density = Double(text), 0...1 ~= density else
        {
            fail(usage)
        }
        settings.training.density = density
    }
    if let text = values["--retries"]
    {
        guard let retries = Int(text), retries >= 0 else
        {
            fail(usage)
        }
        settings.retries = retries
    }
    print(String(format: "%d photos, estimated %.0f s", photos.count, SplatJob.estimate(photos: photos, settings: settings)))

    let fit = try values["--use-cameras"].flatMap { try KnownCameras.read(in: [URL(fileURLWithPath: $0)])?.fit(photos) }
    if let fit
    {
        print("\(fit.matched) of \(fit.total) photos have a camera in the file" + (fit.isGuess ? ", going by parts of their names" : ""))
    }
    else if let path = values["--use-cameras"]
    {
        fail("\(path) has no cameras in it")
    }
    let job = try SplatJob(
        device: device, photos: photos, model: URL(fileURLWithPath: model), settings: settings, known: fit?.reconstruction)
    let found = try job.findCameras()
    print(
        job.timings.map { String(format: "\($0.part) %.1f s", $0.seconds) }.joined(separator: ", ")
            + String(format: ", GPU memory %.1f GB", Double(device.currentAllocatedSize) / 1e9))
    job.log.forEach { print("  " + $0) }
    print(
        String(
            format: "cameras after %.1f s: %d of %d photos, %d points, median error %.2f px", Date().timeIntervalSince(start),
            found.shots.count, photos.count, found.points.count, found.medianError))
    for lens in Dictionary(grouping: found.shots, by: { "\($0.distortion.k1) \($0.distortion.k2) \($0.camera.focal.x)" }).values.sorted(
        by: { $0.count > $1.count })
    {
        print(
            String(
                format: "  %d photos of %d x %d: focal %.1f %.1f, k1 %.4f, k2 %.4f", lens.count, lens[0].camera.width,
                lens[0].camera.height,
                lens[0].camera.focal.x, lens[0].camera.focal.y, lens[0].distortion.k1, lens[0].distortion.k2))
    }
    if let lens = found.shots.compactMap(\.fisheye).first
    {
        print(
            String(
                format: "  fisheye lens of %d x %d: focal %.1f %.1f, center %.1f %.1f, k1 %.4f, k2 %.4f", lens.width, lens.height,
                lens.focal.x, lens.focal.y, lens.center.x, lens.center.y, lens.distortion.k1, lens.distortion.k2))
    }
    let changes = found.shots.map { max($0.gain.max(), 1 / $0.gain.min()) - 1 }.sorted()
    let support = found.shots.map(\.support).sorted()
    print(
        String(
            format: "  colors differ by %.1f%% median, %.1f%% at most; points per photo %d least, %d median",
            changes[changes.count / 2] * 100, changes.last! * 100, support[0], support[support.count / 2]))
    found.leftOut.forEach { print("  left out: \(photos[$0.photo].name), \($0.reason)") }
    if let folder = values["--colmap"]
    {
        let scene = try ColmapScene(folder: URL(fileURLWithPath: folder), images: values["--images"] ?? "images", holdOut: false)
        let known = Dictionary(uniqueKeysWithValues: scene.train.map { ($0.url.deletingPathExtension().lastPathComponent, $0.camera) })
        func compare(_ name: String, _ cameras: [(photo: Int, camera: Camera)])
        {
            let both = cameras.compactMap { c in known[photos[c.photo].url.deletingPathExtension().lastPathComponent].map { (c.camera, $0) }
            }
            print("\(name), \(both.count) cameras: \(PoseComparison(estimated: both.map(\.0), reference: both.map(\.1)))")
        }
        compare("guessed", job.guesses)
        compare("refined", found.shots.map { ($0.photo, $0.camera) })
    }
    if let path = values["--cameras"]
    {
        try found.save(to: URL(fileURLWithPath: path), photos: photos)
    }
    if values["--train"] == "off"
    {
        exit(0)
    }
    let wholePhotos = PhotoInfo.wholePhotos(photos, among: Array(photos.indices))
    let heldOut = holdOutInterval.map { interval in stride(from: 0, to: wholePhotos.count, by: interval).flatMap { wholePhotos[$0] } } ?? []
    let (trainer, held) = try job.makeTrainer(found, holdOut: Set(heldOut))
    func compare(_ when: String) throws
    {
        let measuring = Date()
        let match = try trainer.photoMatch()
        print(String(format: "\(when): photos used for training: PSNR %.2f dB, measured in %.1f s", match, Date().timeIntervalSince(measuring)))
        guard !held.isEmpty else
        {
            return
        }
        try trainer.learnControllers()
        let quality = ImageQuality.all(try held.map { try trainer.render($0) }, held.map(\.image.photo))
        let count = Double(quality.count)
        print(
            String(
                format: "\(when): %d held-out photos: PSNR %.2f dB, SSIM %.3f", quality.count, quality.reduce(0) { $0 + $1.psnr } / count,
                quality.reduce(0) { $0 + $1.ssim } / count))
    }
    job.log.filter { $0.hasPrefix("LiDAR") }.forEach { print("  " + $0) }
    try job.train(trainer)
    print(
        job.timings.suffix(2).map { String(format: "\($0.part) %.1f s", $0.seconds) }.joined(separator: ", ")
            + String(format: ", %d splats, GPU memory %.1f GB", trainer.splatCount, Double(device.currentAllocatedSize) / 1e9))
    if let steps = count("--refine", 100...)
    {
        try compare("before refining")
        let start = Date()
        try trainer.refine(steps: steps)
        print(String(format: "refined for %.1f s", Date().timeIntervalSince(start)))
    }
    if let path = values["--output"]
    {
        try trainer.write(to: URL(fileURLWithPath: path))
    }
    print(String(format: "done after %.1f s", Date().timeIntervalSince(start)))
    try compare("done")
}
catch
{
    fail("\(error)")
}
