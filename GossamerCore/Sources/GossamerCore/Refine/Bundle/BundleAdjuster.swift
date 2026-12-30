import Accelerate
import Foundation
import simd

/// Moves all cameras and points at once until the points project onto their observations.
///
/// Levenberg-Marquardt with a Cauchy loss. Points are eliminated first (Schur complement), which leaves a dense system in
/// the cameras. Photos of one lens share its focal lengths and distortion. With `shifts`, it also finds the principal point of
/// each photo, near where the others of that lens have theirs. Phones stabilize and align their crops, so it moves from photo to
/// photo, and close up it may be far from the center of the image. Turning the camera looks almost the same, but not quite.
///
/// Lenses in `isFisheye` place a detail by its angle instead of the tangent of it. See `Fisheye`.
///
/// Photos of one rig were taken at the same time and place, each turned by a known amount. They move as one.
struct BundleAdjuster
{
    /// Focal lengths, k1 and k2.
    typealias LensValues = SIMD4<Double>

    let template: [Camera]
    let lensOf: [Int]
    let bends: [Bool]
    let isExact, isFisheye: [Bool] // Per lens
    let rigOf: [Int]
    let turns: [simd_double3x3]
    let rigLens: [Int]
    let shifts: Bool
    let usualCenters: [SIMD2<Double>] // Per lens
    let photos: [Int32]
    let pixels: [SIMD2<Double>] // Relative to the image center
    let starts: [Int]
    /// Per point, its number among those given
    let order: [Int]
    /// Points that take about as long to handle as those of any other share
    let shares: [Range<Int>]
    var state: State

    /// `lenses` numbers each camera's lens. Lenses in `bends` have their distortion solved for, others keep it. Observations
    /// are where details appear in the photos, distortion included. Lenses in `isExact` keep all they have. `rigs` numbers the rigs from 0, and
    /// `turns` are from the rig to each camera.
    init(
        cameras: [Camera], lenses: [Int]? = nil, distortions: [Distortion]? = nil, bends: [Bool]? = nil, shifts: Bool = false,
        isExact: [Bool]? = nil, isFisheye: [Bool]? = nil, rigs: [Int]? = nil, turns: [simd_float3x3]? = nil,
        points: [SIMD3<Float>], tracks: [Track]
    )
    {
        self.shifts = shifts
        precondition(points.count == tracks.count)
        let order = Self.order(tracks)
        self.order = order
        template = cameras
        let lensOf = lenses ?? [Int](repeating: 0, count: cameras.count)
        self.lensOf = lensOf
        let count = distortions?.count ?? (lensOf.max() ?? 0) + 1
        self.bends = bends ?? [Bool](repeating: false, count: count)
        self.isExact = isExact ?? [Bool](repeating: false, count: count)
        self.isFisheye = isFisheye ?? [Bool](repeating: false, count: count)
        let rigOf = rigs ?? Array(cameras.indices)
        let own =
            turns?.map { t in simd_double3x3(SIMD3(t[0]), SIMD3(t[1]), SIMD3(t[2])) }
            ?? [simd_double3x3](repeating: matrix_identity_double3x3, count: cameras.count)
        self.rigOf = rigOf
        self.turns = own
        var firsts = [Int](repeating: -1, count: (rigOf.max() ?? -1) + 1)
        for (i, rig) in rigOf.enumerated() where firsts[rig] < 0
        {
            firsts[rig] = i
        }
        rigLens = firsts.map { lensOf[$0] }
        let counts = order.map { tracks[$0].observations.count }
        var starts = [0]
        starts.reserveCapacity(counts.count + 1)
        for count in counts
        {
            starts.append(starts.last! + count)
        }
        self.starts = starts
        shares = Self.shares(counts)
        photos = Self.values(tracks, order, starts) { Int32($0.photo) }
        let middles = cameras.map(Self.middle)
        pixels = Self.values(tracks, order, starts) { SIMD2<Double>($0.position - middles[$0.photo]) }
        let values = (0..<count).map { l -> LensValues in
            let own = zip(cameras, lensOf).filter { $0.1 == l }.map { SIMD2<Double>($0.0.focal) }
            let focal = own.isEmpty ? SIMD2(1, 1) : own.reduce(.zero, +) / Double(own.count)
            let d = distortions?[l] ?? Distortion()
            return LensValues(focal.x, focal.y, Double(d.k1), Double(d.k2))
        }
        let poses = firsts.map { i in
            let camera = cameras[i]
            let back = own[i].transpose
            return Pose(r: back * camera.matrix, t: back * SIMD3(camera.translation), center: SIMD2(camera.center - Self.middle(camera)))
        }
        usualCenters = (0..<count).map { l in
            let own = zip(poses, firsts).filter { lensOf[$0.1] == l }.map(\.0.center)
            return own.reduce(.zero, +) / Double(max(own.count, 1))
        }
        state = State(poses: poses, lenses: values, points: order.map { SIMD3(points[$0]) })
    }

    /// One per observation, those of the first point in `order` first
    private static func values<Value: Sendable>(
        _ tracks: [Track], _ order: [Int], _ starts: [Int], _ value: @Sendable (Track.Observation) -> Value
    ) -> [Value]
    {
        [Value](unsafeUninitializedCapacity: starts.last!) { buffer, filled in
            nonisolated(unsafe) let output = buffer
            concurrentChunks(order.count, size: 2048) { points in
                for point in points
                {
                    for (k, observation) in tracks[order[point]].observations.enumerated()
                    {
                        output.initializeElement(at: starts[point] + k, to: value(observation))
                    }
                }
            }
            filled = starts.last!
        }
    }

    var cameras: [Camera]
    {
        template.indices.map { i in
            let camera = template[i]
            let pose = state.poses[rigOf[i]]
            let rows = (turns[i] * pose.r).transpose
            return Camera(
                rotation: (SIMD3(rows[0]), SIMD3(rows[1]), SIMD3(rows[2])), translation: SIMD3<Float>(turns[i] * pose.t),
                focal: SIMD2(state.lenses[lensOf[i]].lowHalf),
                center: Self.middle(camera) + SIMD2(pose.center), width: camera.width, height: camera.height)
        }
    }

    private static func middle(_ camera: Camera) -> SIMD2<Float>
    {
        SIMD2(Float(camera.width), Float(camera.height)) / 2
    }

    var distortions: [Distortion] { state.lenses.map { Distortion(k1: Float($0.z), k2: Float($0.w)) } }

    var points: [SIMD3<Float>]
    {
        var points = [SIMD3<Float>](repeating: .zero, count: order.count)
        for (point, position) in zip(order, state.points)
        {
            points[point] = SIMD3(position)
        }
        return points
    }

    /// By the first photo that sees each point, then by the last, so that points in much the same photos come together. Each pair of photos has
    /// its own place in the equations, and fetching those from all over takes longer than the arithmetic.
    private static func order(_ tracks: [Track]) -> [Int]
    {
        // Nothing in here throws.
        let keys = try! concurrentElements(tracks.count) { index -> UInt64 in
            let track = tracks[index]
            var first = Int.max
            var last = 0
            for observation in track.observations
            {
                first = min(first, observation.photo)
                last = max(last, observation.photo)
            }
            return track.observations.isEmpty ? 0 : UInt64(first) << 32 | UInt64(last)
        }
        return RadixOrder(codes: keys).sorted()
    }

    /// `scale` is the error in pixels beyond which an observation starts to lose influence.
    mutating func solve(scale: Double, iterations: Int = 30, until: Double = 1e-6)
    {
        solve(scale: scale, iterations: iterations, until: until) { _ in }
    }

    /// Stops early once an iteration improves the result by less than the share `until`. `progress` gets the share of the
    /// iterations done, and may throw to stop.
    mutating func solve(scale: Double, iterations: Int = 30, until: Double = 1e-6, progress: (Double) throws -> Void) rethrows
    {
        let sums = (0..<Self.chunks).map { _ in NormalSums(poses: state.poses.count, size: size, lenses: state.lenses.count) }
        var damping = 1e-4
        var cost = self.cost(state, scale)
        for i in 0..<iterations
        {
            try progress(Double(i) / Double(iterations))
            var accepted = false
            var change = 0.0
            for _ in 0..<8
            {
                if let next = step(scale, damping, sums)
                {
                    let new = self.cost(next, scale)
                    if new < cost
                    {
                        change = (cost - new) / cost
                        state = next
                        cost = new
                        accepted = true
                        damping = max(damping / 5, 1e-10)
                        break
                    }
                }
                damping *= 6
            }
            if !accepted || change < until
            {
                break
            }
        }
    }

    static let chunks = 10
    /// Unknowns per photo.
    var size: Int { shifts ? 8 : 6 }

    /// Each point costs something per photo, and more per pair of photos that see it.
    private static func shares(_ observationCounts: [Int]) -> [Range<Int>]
    {
        let costs = observationCounts.map { $0 * ($0 + 12) }
        let total = costs.reduce(0, +)
        var ends: [Int] = []
        var sum = 0
        for (point, cost) in costs.enumerated()
        {
            while sum * chunks >= total * (ends.count + 1), ends.count < chunks - 1
            {
                ends.append(point)
            }
            sum += cost
        }
        ends += [Int](repeating: costs.count, count: chunks - ends.count)
        return zip([0] + ends, ends).map { $0..<$1 }
    }

    /// Splits the points.
    func parallel<T: Sendable>(_ body: @Sendable (Range<Int>) -> T) -> [T]
    {
        split { body($1) }
    }

    func split<T: Sendable>(_ body: @Sendable (Int, Range<Int>) -> T) -> [T]
    {
        try! concurrentMap(Self.chunks) { body($0, shares[$0]) }
    }

    /// Keeps principal points close to those of the lens's other photos where a photo says little about it.
    var usualShift: Double { 0.01 * Double(max(template[0].width, template[0].height)) }

    /// Keeps distortion small where few photos say anything about it.
    static let usualBend = 0.2
}
