import Foundation
import GossamerCore
import Metal

private let movingUsage = """
    usage: gossamer moving <movies> --model model [--start 0] [--length 2] [--rate frames per second] [--size 1920|full] [--output splats.trigsbin]
                [--steps 3000] [--density 0.5] [--degree 0-3] [--fade 0.997] [--depth 0.5] [--lidar off] [--seed 0] [--colors off] [--cameras folder] [--use-cameras folder] [--hold-out n,...] [--score clip folder] [--train off]
                [--sync auto|sound|timecode|start] [--nudge 0,0,2,...] [--moving-cameras on] [--lenses all|first] [--adjust on|off] [--dropout 0-0.9]
                [--timing on|off] [--align on|off]
    Makes a moving splat of at least 3 movies of the same moment, whose cameras stand still. With
    --moving-cameras on, they may have moved, as phones in hands do. --start and --length are in seconds, from when
    the last movie starts. It uses all frames of the slowest movie, and as many of the others, or about --rate per second if that is less. --cameras saves the cameras, and
    --use-cameras takes them from a folder of COLMAP or Gossamer instead of looking for them. --hold-out leaves the nth movies out of training and compares them with renders;
    all lenses of a phone. They still help to find the cameras. --lidar off leaves out the depth
    that Gossamer Capture recorded. --score compares renders with cameras that were held out.
    --sync timecode uses sound only for movies without one. --sync start takes the first frames of all movies as the same moment. --nudge tells for each movie how many frames later than thought it
    started. --adjust off leaves the cameras where they were found, instead of correcting them while training. --dropout is
    the share of splats that each view does without while training. --timing tells whether to learn while training how far the
    cameras' clocks are off, by up to a frame. Without it, that is done unless all are phones of one take.
    --align off scores held-out cameras only from where they were found, which is quicker.
    """

private let movingOptions: Set<String> = [
    "--model", "--depth", "--lidar", "--start", "--length", "--rate", "--size", "--output", "--steps", "--density", "--degree", "--fade",
    "--seed", "--colors", "--cameras", "--hold-out", "--score", "--train", "--sync", "--nudge", "--use-cameras", "--moving-cameras", "--lenses", "--adjust",
    "--dropout", "--timing", "--align"
]

func makeMovingSplat(_ arguments: [String]) throws
{
    let (inputs, values) = readMovingArguments(arguments)
    guard inputs.count >= 3, let model = values["--model"] else
    {
        fail(movingUsage)
    }
    let device = MTLCreateSystemDefaultDevice()!
    let start = Date()
    let movies = try lineUp(inputs, values)
    let starts = movies.starts.map { String(format: "%.4f", $0) }.joined(separator: " ")
    let clocks = Dictionary(grouping: movies.clocks, by: \.rawValue).map { "\($0) (\($1.count))" }.sorted().joined(separator: " and ")
    let lined = "\(movies.fileCount) movies with \(movies.movies.count) lenses share %.1f s, lined up by \(clocks) in %.1f s: "
    print(String(format: lined, movies.length, Date().timeIntervalSince(start)) + starts)
    let settings = movieSettings(values)
    let known = try values["--use-cameras"].map { try readCameras(URL(fileURLWithPath: $0), movies) }
    let job = try MovieJob(device: device, movies: movies, cameraModel: URL(fileURLWithPath: model), settings: settings, known: known)
    let seconds = MovieJob.estimate(movies: movies, settings: settings)
    print(String(format: "%d frames at %.2f per second, estimated %.0f s", job.frameCount, job.frameRate, seconds))
    let found: Reconstruction
    do
    {
        found = try job.findCameras()
    }
    catch
    {
        job.log.forEach { print("  " + $0) }
        throw error
    }
    printCameras(found, try movies.stills(at: 0), Date().timeIntervalSince(start))
    if let path = values["--cameras"]
    {
        var use = SavedCameras.Use()
        use.clock = movies.clock.rawValue
        use.nudges = movies.nudges
        try found.save(to: URL(fileURLWithPath: path), photos: movies.stills(at: 0), isMoving: true, use: use)
    }
    if values["--train"] != "off"
    {
        try trainMovingSplat(job, found, values, device, start)
    }
    job.log.forEach { print("  " + $0) }
    print(job.timings.map { String(format: "\($0.part) %.1f s", $0.seconds) }.joined(separator: ", "))
}

private func readCameras(_ folder: URL, _ movies: MovieSet) throws -> Reconstruction
{
    guard let known = try KnownCameras.read(in: [folder]) else
    {
        fail("\(folder.path) has no cameras in it")
    }
    let fit = try known.fit(movies.stills(at: 0), isMoving: true)
    print("the cameras come from a file" + (fit.isGuess ? ", going by parts of the movies' names" : ""))
    return fit.reconstruction
}

private func readMovingArguments(_ arguments: [String]) -> (inputs: [URL], values: [String: String])
{
    var arguments = arguments[...]
    var values: [String: String] = [:]
    var inputs: [URL] = []
    while let argument = arguments.popFirst()
    {
        guard argument.hasPrefix("--") else
        {
            inputs.append(URL(fileURLWithPath: argument))
            continue
        }
        guard movingOptions.contains(argument), let value = arguments.popFirst() else
        {
            fail(movingUsage)
        }
        values[argument] = value
    }
    return (inputs, values)
}

private func lineUp(_ inputs: [URL], _ values: [String: String]) throws -> MovieSet
{
    let clocks: [String: MovieSet.Clock?] = ["auto": nil, "sound": .sound, "timecode": .timecode, "start": .firstFrames]
    guard let clock = clocks[values["--sync"] ?? "auto"] else
    {
        fail(movingUsage)
    }
    let nudges = (values["--nudge"] ?? "").split(separator: ",").map { Int($0) }
    guard nudges.isEmpty || nudges.count == inputs.count && !nudges.contains(nil) else
    {
        fail(movingUsage)
    }
    var movies = try MovieSet(inputs, by: clock, usesAllLenses: values["--lenses"] != "first")
    for (movie, frames) in nudges.enumerated() where frames != 0
    {
        guard let nudged = movies.nudging(movie, by: frames!) else
        {
            throw GossamerError.scene("these movies don't show the same moment")
        }
        movies = nudged
    }
    return movies
}

private func movieSettings(_ values: [String: String]) -> MovieSettings
{
    var settings = MovieSettings()
    settings.start = values["--start"].flatMap(Double.init) ?? settings.start
    settings.length = values["--length"].flatMap(Double.init) ?? settings.length
    settings.frameRate = values["--rate"].flatMap(Double.init) ?? settings.frameRate
    if let size = values["--size"]
    {
        settings.longestSide = size == "full" ? nil : Int(size)
    }
    settings.training.steps = values["--steps"].flatMap(Int.init) ?? settings.training.steps
    settings.training.density = values["--density"].flatMap(Double.init) ?? settings.training.density
    settings.training.degree = values["--degree"].flatMap(Int.init) ?? settings.training.degree
    settings.training.fade = values["--fade"].flatMap(Float.init) ?? settings.training.fade
    settings.training.depth = values["--depth"].flatMap(Float.init) ?? settings.training.depth
    settings.training.dropout = values["--dropout"].flatMap(Float.init)
    settings.training.seed = values["--seed"].flatMap(UInt64.init) ?? settings.training.seed
    settings.camerasMove = values["--moving-cameras"] == "on"
    if let timing = values["--timing"]
    {
        settings.training.learnsTiming = timing == "on"
    }
    if let adjust = values["--adjust"]
    {
        settings.training.adjustsCameras = adjust == "on"
    }
    if values["--lidar"] == "off"
    {
        settings.usesLidar = false
    }
    if values["--colors"] == "off"
    {
        settings.training.learnsCameras = false
    }
    return settings
}

private func printCameras(_ found: Reconstruction, _ stills: [PhotoInfo], _ seconds: Double)
{
    print(String(format: "cameras after %.1f s: %d points, median error %.2f px", seconds, found.points.count, found.medianError))
    for shot in found.shots
    {
        let doubt = found.doubt(shot) == nil ? "" : ", may be in the wrong place"
        let colors = String(format: "; colors times %.3f %.3f %.3f", shot.gain.x, shot.gain.y, shot.gain.z)
        print("  \(stills[shot.photo].movieName): \(shot.support) matches" + doubt + colors)
    }
}

private func trainMovingSplat(
    _ job: MovieJob, _ found: Reconstruction, _ values: [String: String], _ device: MTLDevice, _ start: Date
) throws
{
    var files: [URL] = []
    for url in job.movies.movies where !files.contains(url)
    {
        files.append(url)
    }
    let chosen = Set((values["--hold-out"] ?? "").split(separator: ",").compactMap { Int($0) }.map { $0 - 1 })
    let out = Set(job.movies.movies.indices.filter { chosen.contains(files.firstIndex(of: job.movies.movies[$0])!) })
    let (trainer, held) = try job.makeTrainer(found, holdOut: out)
    let ready = Date().timeIntervalSince(start)
    print(String(format: "ready to train after %.1f s: %d splats, %d of them moving", ready, trainer.splatCount, trainer.movingCount))
    try job.train(trainer)
    let done = Date().timeIntervalSince(start)
    let memory = Double(device.currentAllocatedSize) / 1e9
    let counts = "\(trainer.splatCount) splats, \(trainer.movingCount) of them moving"
    print(String(format: "done after %.1f s: \(counts), GPU memory %.1f GB", done, memory))
    if let path = values["--output"]
    {
        try trainer.writeTrigsbin(to: URL(fileURLWithPath: path), frames: job.frameCount, frameRate: job.frameRate)
    }
    print(String(format: "frames used for training: PSNR %.2f dB", try trainer.photoMatch()))
    for movie in out.sorted()
    {
        try scoreHeldOut(trainer, held.filter { $0.movie == movie }, movie, aligns: values["--align"] != "off")
    }
    if let folder = values["--score"]
    {
        try Clip.score(trainer, URL(fileURLWithPath: folder))
    }
}

private func scoreHeldOut(_ trainer: Trainer, _ frames: [HeldOutFrame], _ movie: Int, aligns: Bool) throws
{
    let renders = try frames.map { try trainer.render($0.camera) }
    let quality = zip(renders, frames).map { ImageQuality($0, $1.image.photo) }
    let moving = mean(zip(frames, renders).compactMap { $0.movingPSNR($1) })
    let full = mean(quality.map(\.psnr))
    let similarity = mean(quality.map(\.ssim))
    let numbers = String(format: "performers %.2f dB, full frame %.2f dB, SSIM %.3f", moving, full, similarity)
    print("held-out movie \(movie + 1): \(numbers)")
    guard aligns else
    {
        return
    }
    let places = try trainer.align(frames.map { ($0.image, $0.camera) })
    let aligned = try zip(places, frames).map { try trainer.render($0).matchingColors(of: $1.image.photo) }
    let fitted = zip(aligned, frames).map { ImageQuality($0, $1.image.photo) }
    let results = (mean(zip(frames, aligned).compactMap { $0.movingPSNR($1) }), mean(fitted.map(\.psnr)), mean(fitted.map(\.ssim)))
    print(
        "held-out movie \(movie + 1), aligned: "
            + String(format: "performers %.2f dB, full frame %.2f dB, SSIM %.3f", results.0, results.1, results.2))
}

private func mean(_ values: [Double]) -> Double
{
    values.reduce(0, +) / Double(max(values.count, 1))
}
