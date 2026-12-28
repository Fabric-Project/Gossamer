import Foundation
import simd

/// Tells where a phone is while it films, from corners that it follows from frame to frame, and from how the phone turned. Like AR apps do, but next to a
/// second camera, which ARKit doesn't allow.
///
/// Small errors add up along the way, most of all in how large its unit is, and it never recognizes a place. Finding the cameras later corrects that, which starts from here. LiDAR only
/// tells how long a meter is: it reads what is closer than 0.7 m as much farther away, and when corners started from that, the way came out 10 times worse.
public struct PoseTracker: Sendable
{
    /// Corners to follow, and the side of the squares of which each gets at most one
    static let wanted = 160, cell = 24
    /// How far off corners are found, in pixels
    static let noise: Float = 0.7
    var corners: [Corner] = []
    private var last: Frame?, pose: Pose?
    /// Meters per second
    private var speed = SIMD3<Float>.zero
    private var lostFor = 0
    /// How many corners say that this many units make a meter, in steps of 5%
    private var votes = [Float](repeating: 0, count: 120)
    private static let voteStep: Float = 0.05
    /// When corners last voted. Votes fade within `memory` seconds, because the unit changes along the way.
    private var voted = 0.0
    private static let memory = 1.5
    /// The last few frames: where corners were, as shares of the picture's size, and how far away
    private var views: [(seconds: Double, corners: [(at: SIMD2<Float>, own: Float)])] = []
    /// How many units make a meter, as LiDAR tells so far, or 0
    public private(set) var perMeter: Float = 0

    public init() {}

    /// The next frame of the wide camera
    public mutating func add(_ frame: Frame) -> Pose
    {
        defer { last = frame }
        guard let last, let before = pose, frame.seconds - last.seconds < 0.5, frame.seconds > last.seconds,
            frame.picture.width == last.picture.width
        else
        {
            return begin(frame)
        }
        let seconds = Float(frame.seconds - last.seconds)
        var predicted = before
        predicted.turn = frame.turn * last.turn.transpose * before.turn
        predicted.place += speed * seconds
        followCorners(from: last, before, to: frame, predicted)
        var solver = PoseSolver(frame: frame, corners: corners, predicted: predicted, seconds: seconds)
        var (now, agree) = solver.solve()
        now.support = agree.count { $0 }
        if now.support < 12
        {
            guess(&now, before, predicted, seconds)
        }
        else
        {
            lostFor = 0
            speed = 0.5 * speed + 0.5 * (now.place - before.place) / seconds
            keepCorners(agree, frame, now)
        }
        remember(frame, now)
        find(frame, &now)
        pose = now
        return now
    }

    /// Starts anew, where it was last.
    private mutating func begin(_ frame: Frame) -> Pose
    {
        var first = Pose(
            turn: frame.turn, place: pose?.place ?? .zero, distance: pose?.distance ?? 1.5, support: 0, stretch: (pose?.stretch ?? -1) + 1)
        corners = []
        speed = .zero
        forgetMeters()
        find(frame, &first)
        pose = first
        return first
    }

    private mutating func followCorners(from last: Frame, _ before: Pose, to frame: Frame, _ now: Pose)
    {
        corners = corners.compactMap { corner in
            let place = corner.place
            guard let old = Self.project(place, before, last), let new = Self.project(place, now, frame),
                let at = PatchFollower.follow(corner.at, corner.at + new - old, last.picture, frame.picture)
            else
            {
                return nil
            }
            var moved = corner
            moved.at = at
            return moved
        }
    }

    /// There is nothing to hold on to, such as in a dark or plain frame.
    private mutating func guess(_ now: inout Pose, _ before: Pose, _ predicted: Pose, _ seconds: Float)
    {
        lostFor += 1
        now.turn = predicted.turn
        now.place = before.place + speed * seconds
        speed *= 0.8
        if lostFor > 10
        {
            now.stretch += 1
            lostFor = 0
            corners = []
            forgetMeters()
        }
    }

    private mutating func keepCorners(_ agree: [Bool], _ frame: Frame, _ now: Pose)
    {
        corners = zip(corners, agree).compactMap { corner, isRight in
            var next = corner
            next.misses = isRight ? 0 : corner.misses + 1
            if isRight
            {
                Self.measure(&next, frame, now)
            }
            return next.misses < 3 && next.nearness > 0.02 ? next : nil
        }
    }

    /// Compares how far away corners were at `seconds` with the `meters` that LiDAR measured then, row by row, which lie as they are stored. Where LiDAR is
    /// wrong, it is by all kinds of factors, but where it is right, by none. So the factor that most agree on is the one. False if that frame isn't known,
    /// or no longer.
    @discardableResult public mutating func compare(with meters: [Float], width: Int, height: Int, at seconds: Double) -> Bool
    {
        guard let view = views.last(where: { abs($0.seconds - seconds) < 0.005 }) else
        {
            return false
        }
        fadeVotes(seconds)
        let nearest = max(nearestToTrust(meters), 0.1) * 1.1
        for (at, own) in view.corners
        {
            let x = min(Int(at.x * Float(width)), width - 1)
            let y = min(Int(at.y * Float(height)), height - 1)
            let there = meters[y * width + x]
            if there > nearest, there < 4
            {
                vote(own / there)
            }
        }
        countVotes()
        return true
    }

    private mutating func fadeVotes(_ seconds: Double)
    {
        let faded = Float(exp((voted - seconds) / Self.memory))
        voted = seconds
        for k in votes.indices
        {
            votes[k] *= min(faded, 1)
        }
    }

    /// Shared by two neighbors, so that it doesn't matter where one ends
    private mutating func vote(_ ratio: Float)
    {
        let place = log(ratio) / Self.voteStep + Float(votes.count) / 2
        let k = Int(place.rounded(.down))
        let share = place - Float(k)
        guard k >= 0, k + 1 < votes.count else
        {
            return
        }
        votes[k] += 1 - share
        votes[k + 1] += share
    }

    private mutating func countVotes()
    {
        let around = votes.indices.map { votes[max($0 - 1, 0)...min($0 + 1, votes.count - 1)].reduce(0, +) }
        guard let best = votes.indices.max(by: { around[$0] < around[$1] }), around[best] > 40 else
        {
            return
        }
        let near = max(best - 1, 0)...min(best + 1, votes.count - 1)
        let middle = near.reduce(Float(0)) { $0 + votes[$1] * Float($1) } / around[best]
        perMeter = exp((middle - Float(votes.count) / 2) * Self.voteStep)
    }

    private mutating func forgetMeters()
    {
        votes = [Float](repeating: 0, count: votes.count)
        perMeter = 0
        views = []
    }

    /// Keeps where corners are in `frame`, and how far away, for depth that comes later.
    private mutating func remember(_ frame: Frame, _ pose: Pose)
    {
        if views.count == 8
        {
            views.removeFirst()
        }
        guard pose.support >= 12 else
        {
            views.append((frame.seconds, []))
            return
        }
        let size = SIMD2(Float(frame.picture.width), Float(frame.picture.height))
        let sure = corners.compactMap { corner -> (at: SIMD2<Float>, own: Float)? in
            let own = (pose.turn * (corner.place - pose.place)).z
            return corner.doubt < pow(0.1 * corner.nearness, 2) && own > 0 ? ((corner.at + 0.5) / size, own) : nil
        }
        views.append((frame.seconds, sure))
    }

    // MARK: Steps

    private static func project(_ place: SIMD3<Float>, _ pose: Pose, _ frame: Frame) -> SIMD2<Float>?
    {
        let p = pose.turn * (place - pose.place)
        return p.z > 0.05 ? SIMD2(p.x, p.y) / p.z * frame.focal + frame.center : nil
    }

    /// Learns how far away a corner is from seeing it from elsewhere.
    private static func measure(_ corner: inout Corner, _ frame: Frame, _ pose: Pose)
    {
        // Frames from the same place would only repeat the same error.
        guard simd_distance(corner.measured, pose.place) * corner.nearness > 0.01 else
        {
            return
        }
        let p = pose.turn * (corner.place - pose.place)
        let d = pose.turn * corner.ray * (-1 / (corner.nearness * corner.nearness))
        let u = SIMD2(p.x, p.y) / p.z
        let e = corner.at - (u * frame.focal + frame.center)
        let v = frame.focal * (SIMD2(d.x, d.y) - u * d.z) / p.z
        let noise = 2 * Self.noise * Self.noise
        let sure = noise + corner.doubt * simd_length_squared(v)
        let along = simd_dot(e, v)
        // The first guess may have been wrong altogether.
        if corner.doubt * along * along > 9 * sure * simd_length_squared(v) * corner.doubt
        {
            corner.doubt *= 9
        }
        let gain = corner.doubt / (noise + corner.doubt * simd_length_squared(v))
        corner.nearness = min(max(corner.nearness + gain * along, 0.01), 10)
        corner.doubt = max(corner.doubt * (1 - gain * simd_length_squared(v)), pow(0.003 * corner.nearness, 2))
        corner.measured = pose.place
    }
}
