import Foundation
import Metal
import simd

/// Turns approximate cameras into exact ones: finds the same details in many photos, then solves for the cameras and
/// points that explain where they appear. Photos without a camera are placed along the way.
public final class CameraRefiner
{
    static let smallestAngle: Float = 1.5 * .pi / 180

    let gpu: GPU
    /// Seconds per part of the last call.
    public private(set) var timings: [(part: String, seconds: Double)] = []
    /// What was found along the way, for diagnosis.
    public private(set) var log: [String] = []

    public init(device: MTLDevice) throws
    {
        gpu = try GPU(device: device)
    }

    /// `points` are approximate too, and only decide which photos may show the same things.
    public func refine(_ views: [ColmapScene.View], points: [ColmapScene.Point], neighbors: Int = 24) throws -> Result
    {
        try refine(
            views.map(\.url), cameras: views.map(\.camera),
            pairs: Self.overlapping(views.map(\.camera), points.map(\.position), neighbors: neighbors))
    }

    /// Photos of one size and one lens without distortion.
    public func refine(_ urls: [URL], cameras: [Camera?], pairs: [(Int, Int)], matches: MatchCount = .fast, retries: Int = 1) throws
        -> Result
    {
        precondition(urls.count == cameras.count)
        guard let guess = cameras.compactMap({ $0 }).first else
        {
            throw GossamerError.scene("no photo has a camera to start from")
        }
        let photos = try PhotoSet(urls.map { try PhotoInfo($0) }, processor: ImageProcessor(gpu: gpu))
        return try refine(
            zip(urls, cameras).map { Shot(url: $0, start: $1, guess: guess) }, pairs: pairs, bends: false, count: matches, retries: retries
        ) {
            try photos.resized(Array(urls.indices), longestSide: nil, $0)
        }
    }

    /// Photos without a camera are placed one group after another, from the points that already placed photos agree on.
    /// Only `pairs` of photos are compared. `load` passes on the photos at the size of their cameras, a few at a time.
    /// With `bends`, also finds how the lenses distort. Photos that end up apart from the rest are placed again up to `retries`
    /// times, or stay if they hold together by themselves and `keepsGroups` is on. `watch` sees the cameras and points as they improve. `found`
    /// is already looking for the features of all photos. With `overlaps`, photos without a camera are matched while the others are solved for.
    func refine(
        _ shots: [Shot], pairs: [(Int, Int)], bends: Bool, count: MatchCount = .fast, retries: Int = 1, keepsGroups: Bool = false,
        progress report: @escaping (Double) throws -> Void = { _ in }, watch: (([Camera?], [ColmapScene.Point]) -> Void)? = nil,
        found: BackgroundJob<[Features]>? = nil, overlaps: Bool? = nil,
        load: (([(photo: Int, image: PixelImage)]) throws -> Void) throws -> Void
    ) throws -> Result
    {
        var shots = shots
        for (index, start) in TurnGuide(shots.map(\.sensed), shots.map(\.start)).corrected(shots.map(\.start)).enumerated()
        {
            shots[index].start = start
        }
        let refinement = CameraRefinement(PhotoLayout(shots), pairs: pairs, bends: bends, keepsGroups: keepsGroups, report: report, watch: watch)
        defer {
            timings = refinement.timings
            log = refinement.log
        }
        guard shots.contains(where: { $0.start != nil }) else
        {
            throw GossamerError.scene("no photo has a camera to start from")
        }
        refinement.updateTemplates()
        try refinement.findFeatures(gpu: gpu, limit: count.details, found: found, load: load)
        // Nothing may go on once this ends, whether or not it worked out.
        defer { refinement.lateMatches?.job.cancel() }
        try refinement.findCandidates(gpu: gpu, overlaps: overlaps ?? StageOverlap.hasRoom(on: gpu.device))
        return try refinement.solveAll(gpu: gpu, retries: retries)
    }
}
