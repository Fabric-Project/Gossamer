import Foundation
import simd

/// One run of `CameraRefiner`: the cameras, lenses and matches as they get better.
///
/// The steps are in extensions: features and matches, lenses, solving, placing photos without a camera, and the result.
final class CameraRefinement
{
    /// Error in pixels up to which an observation counts, and where the solver starts to doubt it, per round.
    typealias Round = (limit: Float, scale: Double)
    static let approximateRounds: [Round] = [(40, 8), (12, 3), (5, 1.5)]
    static let exactRounds: [Round] = [(5, 1.5), (3, 1), (2, 1)]
    /// From here on, all solves but the last go by some of the points only.
    static let manyPhotos = 50

    let layout: PhotoLayout
    let pairs: [(Int, Int)]
    /// Whether to find how the lenses distort
    let bends: Bool
    /// Whether all photos know from the start where they were taken
    let isPosed: Bool
    /// Whether sets of photos that see too little of each other all stay
    let keepsGroups: Bool
    /// The approximate cameras this began with
    let startCameras: [Camera?]
    let report: (Double) throws -> Void
    let watch: (([Camera?], [ColmapScene.Point]) -> Void)?

    var timings: [(part: String, seconds: Double)] = []
    var log: [String] = []
    private var clock = Date()
    private var reached = 0.0

    var features: [Features] = []
    /// Per pair, all that look alike, whether or not cameras agree
    var candidates: [[FeatureMatcher.Match]] = []
    /// Until these are done, only their job may use the GPU.
    var lateMatches: LateMatches?
    /// As last solved, to look at
    var points: [ColmapScene.Point] = []

    var cameras: [Camera?]
    /// Per photo, the camera to try first if it has none
    var templates: [Camera]
    /// Per lens
    var distortions: [Distortion]
    /// Per lens, whether any camera confirmed its focal length
    var isKnown: [Bool]
    /// Per lens, whether its distortion is solved for
    var canBend: [Bool]
    /// Per group, its lens if it is a fisheye photo
    var fisheyes: [Fisheye?]
    /// Where the features would be without distortion. Everything but the solver works with these.
    var idealPositions: [[SIMD2<Float>]] = []
    /// Per pair, the candidates its cameras agree with. Nil if not checked yet.
    var matches: [[FeatureMatcher.Match]?]
    var tracks: [Track] = []
    /// Before the last solve let go of photos
    var lastSolved: Snapshot?
    /// How many given cameras the first solve took back
    var looseCount = 0

    init(
        _ layout: PhotoLayout, pairs: [(Int, Int)], bends: Bool, keepsGroups: Bool, report: @escaping (Double) throws -> Void,
        watch: (([Camera?], [ColmapScene.Point]) -> Void)?
    )
    {
        self.layout = layout
        self.pairs = pairs
        self.bends = bends
        self.report = report
        self.watch = watch
        self.keepsGroups = keepsGroups
        isPosed = layout.shots.allSatisfy { $0.sensed?.pose != nil }
        startCameras = layout.shots.map(\.start)
        cameras = startCameras
        templates = layout.shots.map(\.guess)
        distortions = [Distortion](repeating: Distortion(), count: layout.lensCount)
        isKnown = [Bool](repeating: false, count: layout.lensCount)
        canBend = layout.isExact.map { bends && !$0 }
        fisheyes = layout.members.map { layout.shots[$0[0]].fisheye }
        matches = [[FeatureMatcher.Match]?](repeating: nil, count: pairs.count)
    }

    /// Finds all cameras, once `findFeatures` and `findCandidates` are done.
    func solveAll(gpu: GPU, retries: Int) throws -> CameraRefiner.Result
    {
        try solveStartingCameras()
        try addLateMatches(gpu: gpu)
        try placeAll(retries: retries)
        return try makeResult()
    }

    /// Reports how much is done. Placing photos again must not turn it back.
    func progress(_ share: Double) throws
    {
        reached = max(reached, share)
        try report(reached)
    }

    /// Adds the time since the last call to `part`.
    func lap(_ part: String)
    {
        let seconds = Date().timeIntervalSince(clock)
        if let index = timings.firstIndex(where: { $0.part == part })
        {
            timings[index].seconds += seconds
        }
        else
        {
            timings.append((part, seconds))
        }
        clock = Date()
    }

    var placedCount: Int
    {
        cameras.count { $0 != nil }
    }

    /// Whether both photos of a pair have a camera
    func isPlaced(_ pair: (Int, Int)) -> Bool
    {
        cameras[pair.0] != nil && cameras[pair.1] != nil
    }
}
