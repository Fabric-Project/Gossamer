import Foundation
import simd

/// Learns how far the cameras are from where they were found, along with the splats. Photos of one group move together, as if their cameras were bolted to each
/// other: all frames of a movie, or the parts of a fisheye photo.
///
/// The gradient is that of moving and turning all splats at once, which looks the same as if the camera did the opposite. See `poseSlopes`.
struct CameraPoses
{
    /// What to do with the world before a camera looks at it
    struct Shift
    {
        var turn = simd_double3x3(1), move = SIMD3<Double>.zero

        func applied(to camera: Camera) -> Camera
        {
            let rows = [camera.rotation.0, camera.rotation.1, camera.rotation.2].map { SIMD3<Double>($0) }
            let translation = SIMD3<Double>(camera.translation)
            let turned = rows.map { turn.transpose * $0 }
            var result = camera
            result.rotation = (SIMD3<Float>(turned[0]), SIMD3<Float>(turned[1]), SIMD3<Float>(turned[2]))
            result.translation = SIMD3<Float>(translation + SIMD3(simd_dot(rows[0], move), simd_dot(rows[1], move), simd_dot(rows[2], move)))
            return result
        }

        /// The same after also turning the world around `pivot` by a rotation vector, and moving it
        func after(turning angles: SIMD3<Double>, around pivot: SIMD3<Double>, moving step: SIMD3<Double>) -> Shift
        {
            let size = simd_length(angles)
            let small = size < 1e-15 ? simd_double3x3(1) : simd_double3x3(simd_quatd(angle: size, axis: angles / size))
            return Shift(turn: turn * small, move: turn * (pivot + step - small * pivot) + move)
        }

        /// How far it turns, as a rotation vector
        var angles: SIMD3<Double>
        {
            let q = simd_quatd(turn)
            let sign: Double = q.real < 0 ? -1 : 1
            let size = simd_length(q.imag)
            return size < 1e-15 ? .zero : sign * 2 * atan2(size, abs(q.real)) / size * q.imag
        }
    }

    /// How the loss changes if the world turns or moves
    struct Slope
    {
        var turn, move: SIMD3<Double>
        var isFinite: Bool { (turn + move).sum().isFinite }
    }

    private static let beta1 = 0.9, beta2 = 0.999

    private(set) var shifts: [Shift]
    /// Where the cameras of each group were found, on average. Nil for groups without photos.
    private let places: [SIMD3<Double>?]
    /// Radians that one pixel stands for, and how far away things are about
    private let pixel, distance: Double
    /// Whether the cameras as a whole stay where they are. If all moved along with the splats, nobody could tell.
    private let staysCentered: Bool
    private var moments: [Slope], squares: [SIMD2<Double>], steps: [Int]

    /// `cameras` are as they were found, each with its group.
    init(_ cameras: [(group: Int, camera: Camera)], distance: Float, staysCentered: Bool = true)
    {
        let count = (cameras.map(\.group).max() ?? -1) + 1
        var sums = [(place: SIMD3<Double>, count: Double)](repeating: (.zero, 0), count: count)
        for (group, camera) in cameras
        {
            sums[group].place += SIMD3<Double>(camera.position)
            sums[group].count += 1
        }
        places = sums.map { $0.count > 0 ? $0.place / $0.count : nil }
        let focals = cameras.map { Double($0.camera.focal.x) }.sorted()
        pixel = focals.isEmpty ? 0 : 1 / focals[focals.count / 2]
        self.distance = Double(distance)
        self.staysCentered = staysCentered
        shifts = Array(repeating: Shift(), count: count)
        moments = Array(repeating: Slope(turn: .zero, move: .zero), count: count)
        squares = Array(repeating: .zero, count: count)
        steps = Array(repeating: 0, count: count)
    }

    /// What the cameras of a group turn around: where they are by now
    func pivot(_ group: Int) -> SIMD3<Double>
    {
        place(group) ?? .zero
    }

    private func place(_ group: Int) -> SIMD3<Double>?
    {
        places[group].map { shifts[group].turn.transpose * ($0 - shifts[group].move) }
    }

    /// One Adam step of the groups that took part. What they see moves by at most about `rate` pixels.
    mutating func update(_ slopes: [(group: Int, slope: Slope)], rate: Double)
    {
        guard rate > 0 else
        {
            return
        }
        for (group, own) in Dictionary(grouping: slopes, by: \.group)
        {
            let sum = own.reduce(Slope(turn: .zero, move: .zero)) { Slope(turn: $0.turn + $1.slope.turn, move: $0.move + $1.slope.move) }
            if sum.isFinite
            {
                move(group, sum, rate: rate * pixel)
            }
        }
        if staysCentered
        {
            center()
        }
    }

    private mutating func move(_ group: Int, _ slope: Slope, rate: Double)
    {
        steps[group] += 1
        let (first, second) = (1 - pow(Self.beta1, Double(steps[group])), 1 - pow(Self.beta2, Double(steps[group])))
        let lengths = SIMD2(simd_length_squared(slope.turn), simd_length_squared(slope.move)) / 3
        moments[group].turn += (1 - Self.beta1) * (slope.turn - moments[group].turn)
        moments[group].move += (1 - Self.beta1) * (slope.move - moments[group].move)
        squares[group] += (1 - Self.beta2) * (lengths - squares[group])
        let sizes = SIMD2((squares[group].x / second).squareRoot(), (squares[group].y / second).squareRoot()) + 1e-20
        shifts[group] = shifts[group].after(
            turning: -rate * moments[group].turn / first / sizes.x, around: pivot(group),
            moving: -rate * distance * moments[group].move / first / sizes.y)
    }

    private mutating func center()
    {
        let used = places.indices.compactMap { group in place(group).map { (group: group, now: $0, before: places[group]!) } }
        let count = Double(max(used.count, 1))
        let middle = used.reduce(.zero) { $0 + $1.now } / count
        let moved = used.reduce(.zero) { $0 + $1.now - $1.before } / count
        let turned = used.reduce(.zero) { $0 + shifts[$1.group].angles } / count
        for one in used
        {
            shifts[one.group] = shifts[one.group].after(turning: -turned, around: middle, moving: moved)
        }
    }
}
