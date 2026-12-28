import Foundation
import simd

/// A small gray picture, and copies of half and a quarter of its size
public struct GrayPicture: Sendable {
    static let levels = 3
    public let width, height: Int
    /// The largest first
    private(set) var pixels: [[UInt8]]

    /// `pixels` are rows without gaps.
    public init(width: Int, height: Int, pixels: [UInt8]) {
        (self.width, self.height, self.pixels) = (width, height, [pixels])
        for l in 1..<Self.levels {
            let w = width >> l, h = height >> l, from = width >> (l - 1), larger = self.pixels[l - 1]
            self.pixels.append([UInt8](unsafeUninitializedCapacity: w * h) { to, count in
                larger.withUnsafeBufferPointer { p in
                    for y in 0..<h { for x in 0..<w {
                        let k = 2 * (y * from + x), upper = Int(p[k]) + Int(p[k + 1]), lower = Int(p[k + from]) + Int(p[k + from + 1])
                        to[y * w + x] = UInt8((upper + lower + 2) / 4)
                    } }
                }
                count = w * h
            })
        }
    }

    /// The mean of every `cell` pixels square of a larger picture. A frame's brightness can stay where it is.
    public init(_ from: UnsafePointer<UInt8>, width: Int, height: Int, rowBytes: Int, cell: Int) {
        let (w, h) = (width / cell, height / cell)
        self.init(width: w, height: h, pixels: [UInt8](unsafeUninitializedCapacity: w * h) { to, count in
            var sums = [UInt32](repeating: 0, count: w)
            let share = UInt32(cell * cell)
            for y in 0..<h {
                for x in 0..<w { sums[x] = 0 }
                for v in 0..<cell {
                    let row = from + (y * cell + v) * rowBytes
                    if cell == 4 { for x in 0..<w { let p = row + x * 4; sums[x] &+= UInt32(p[0]) &+ UInt32(p[1]) &+ UInt32(p[2]) &+ UInt32(p[3]) } }
                    else { for x in 0..<w { for u in 0..<cell { sums[x] &+= UInt32(row[x * cell + u]) } } }
                }
                for x in 0..<w { to[y * w + x] = UInt8((sums[x] + share / 2) / share) }
            }
            count = w * h
        })
    }

    /// Energy of the finest detail. Only comparable between pictures that show nearly the same.
    var sharpness: Float {
        pixels[0].withUnsafeBufferPointer { p in
            var sum = 0
            for y in stride(from: 1, to: height - 1, by: 2) { for x in 1..<width - 1 {
                let k = y * width + x, d = 4 * Int(p[k]) - Int(p[k - 1]) - Int(p[k + 1]) - Int(p[k - width]) - Int(p[k + width])
                sum += d * d
            } }
            return Float(sum) / Float(max(width * height / 2, 1))
        }
    }
}

/// Tells where a phone is while it films, from corners that it follows from frame to frame, and from how the phone turned. Like AR apps do, but next to a
/// second camera, which ARKit doesn't allow.
///
/// Small errors add up along the way, most of all in how large its unit is, and it never recognizes a place. Finding the cameras later corrects that, which starts from here. LiDAR only
/// tells how long a meter is: it reads what is closer than 0.7 m as much farther away, and when corners started from that, the way came out 10 times worse.
public struct PoseTracker: Sendable {
    /// What the wide camera saw
    public struct Frame: Sendable {
        public var seconds: Double
        public var picture: GrayPicture
        /// In pixels of `picture`
        public var focal, center: SIMD2<Float>
        /// From directions in which z is up to the camera's, as the gyroscope knows
        public var turn: simd_float3x3

        public init(seconds: Double, picture: GrayPicture, focal: SIMD2<Float>, center: SIMD2<Float>, turn: simd_float3x3) {
            (self.seconds, self.picture, self.focal, self.center, self.turn) = (seconds, picture, focal, center, turn)
        }
    }

    public struct Pose: Sendable, Equatable {
        /// From the world, in which z is up, to the camera
        public var turn: simd_float3x3
        /// Where the camera is
        public var place: SIMD3<Float>
        /// How far away most of what it sees is
        public var distance: Float
        /// How many corners agree. Few mean that the place is a guess.
        public var support: Int
        /// Goes up when the phone lost its way. Places are only comparable where this is equal.
        public var stretch: Int
    }

    private struct Corner: Sendable {
        /// Where it is in the last frame
        var at: SIMD2<Float>
        /// Where it was first seen from, and in which direction, with a z of 1
        var origin, ray: SIMD3<Float>
        /// 1 / how far along the ray it is, and how unsure that is (variance)
        var nearness, doubt: Float
        /// From where the nearness was last measured
        var measured: SIMD3<Float>
        var misses = 0

        var place: SIMD3<Float> { origin + ray / nearness }
    }

    /// Corners to follow, and the side of the squares of which each gets at most one
    private static let wanted = 160, cell = 24
    /// Half the side of the patch that is followed
    private static let radius = 4
    /// How far off corners are found, in pixels
    private static let noise: Float = 0.7
    private var corners: [Corner] = [], last: Frame?, pose: Pose?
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
    public mutating func add(_ frame: Frame) -> Pose {
        defer { last = frame }
        guard let last, var now = pose, frame.seconds - last.seconds < 0.5, frame.seconds > last.seconds, frame.picture.width == last.picture.width else {
            var first = Pose(turn: frame.turn, place: pose?.place ?? .zero, distance: pose?.distance ?? 1.5, support: 0, stretch: (pose?.stretch ?? -1) + 1)
            (corners, speed) = ([], .zero)
            forgetMeters()
            find(frame, &first)
            pose = first
            return first
        }
        let before = now, seconds = Float(frame.seconds - last.seconds)
        now.turn = frame.turn * last.turn.transpose * before.turn
        now.place += speed * seconds

        // Follow
        var kept: [Corner] = [], there: [SIMD2<Float>] = []
        for var corner in corners {
            let place = corner.place
            guard let old = Self.project(place, before, last), let new = Self.project(place, now, frame),
                  let at = Self.follow(corner.at, corner.at + new - old, last.picture, frame.picture) else { continue }
            corner.at = at
            kept.append(corner)
            there.append(at)
        }
        corners = kept

        // Solve for how the phone moved.
        let predicted = now, agree = solve(frame, &now, predicted, seconds)
        now.support = agree.count { $0 }
        if now.support < 12 {
            // Nothing to hold on to, such as a dark or plain frame
            lostFor += 1
            (now.turn, now.place) = (predicted.turn, before.place + speed * seconds)
            speed *= 0.8
            if lostFor > 10 { now.stretch += 1; lostFor = 0; corners = []; forgetMeters() }
        } else {
            lostFor = 0
            speed = 0.5 * speed + 0.5 * (now.place - before.place) / seconds
            var next: [Corner] = []
            for (var corner, isRight) in zip(corners, agree) {
                corner.misses = isRight ? 0 : corner.misses + 1
                if isRight { Self.measure(&corner, frame, now) }
                if corner.misses < 3, corner.nearness > 0.02 { next.append(corner) }
            }
            corners = next
        }
        remember(frame, now)
        find(frame, &now)
        pose = now
        return now
    }

    /// Compares how far away corners were at `seconds` with the `meters` that LiDAR measured then, row by row, which lie as they are stored. Where LiDAR is
    /// wrong, it is by all kinds of factors, but where it is right, by none. So the factor that most agree on is the one. False if that frame isn't known,
    /// or no longer.
    @discardableResult public mutating func compare(with meters: [Float], width: Int, height: Int, at seconds: Double) -> Bool {
        guard let view = views.last(where: { abs($0.seconds - seconds) < 0.005 }) else { return false }
        let step = Self.voteStep, nearest = max(nearestToTrust(meters), 0.1) * 1.1
        let faded = Float(exp((voted - seconds) / Self.memory))
        voted = seconds
        for k in votes.indices { votes[k] *= min(faded, 1) }
        for (at, own) in view.corners {
            let x = min(Int(at.x * Float(width)), width - 1), y = min(Int(at.y * Float(height)), height - 1), there = meters[y * width + x]
            guard there > nearest, there < 4 else { continue }
            // Shared by two neighbors, so that it doesn't matter where one ends
            let place = log(own / there) / step + Float(votes.count) / 2, k = Int(place.rounded(.down)), share = place - Float(k)
            guard k >= 0, k + 1 < votes.count else { continue }
            votes[k] += 1 - share
            votes[k + 1] += share
        }
        func around(_ k: Int) -> Float { votes[max(k - 1, 0)...min(k + 1, votes.count - 1)].reduce(0, +) }
        guard let best = votes.indices.max(by: { around($0) < around($1) }), around(best) > 40 else { return true }
        let near = max(best - 1, 0)...min(best + 1, votes.count - 1), middle = near.reduce(Float(0)) { $0 + votes[$1] * Float($1) } / around(best)
        perMeter = exp((middle - Float(votes.count) / 2) * step)
        return true
    }

    private mutating func forgetMeters() { (votes, perMeter, views) = ([Float](repeating: 0, count: votes.count), 0, []) }

    /// Keeps where corners are in `frame`, and how far away, for depth that comes later.
    private mutating func remember(_ frame: Frame, _ pose: Pose) {
        let size = SIMD2(Float(frame.picture.width), Float(frame.picture.height))
        if views.count == 8 { views.removeFirst() }
        views.append((frame.seconds, pose.support < 12 ? [] : corners.compactMap { corner in
            let own = (pose.turn * (corner.place - pose.place)).z
            return corner.doubt < pow(0.1 * corner.nearness, 2) && own > 0 ? ((corner.at + 0.5) / size, own) : nil
        }))
    }

    // MARK: Steps

    private static func project(_ place: SIMD3<Float>, _ pose: Pose, _ frame: Frame) -> SIMD2<Float>? {
        let p = pose.turn * (place - pose.place)
        return p.z > 0.05 ? SIMD2(p.x, p.y) / p.z * frame.focal + frame.center : nil
    }

    /// Where the patch around `from` is in the next picture, starting to look at `guess`. Nil if it isn't clear.
    private static func follow(_ from: SIMD2<Float>, _ guess: SIMD2<Float>, _ old: GrayPicture, _ new: GrayPicture) -> SIMD2<Float>? {
        let r = radius, side = 2 * r + 1
        var at = guess, isDone = false
        return withUnsafeTemporaryAllocation(of: SIMD3<Float>.self, capacity: side * side) { patch in // Brightness and its slopes
            for l in stride(from: GrayPicture.levels - 1, through: 0, by: -1) {
                let (w, h) = (old.width >> l, old.height >> l), scale = Float(1 << l), p = (from + 0.5) / scale - 0.5, margin = Float(r + 2)
                guard p.x >= margin, p.y >= margin, p.x < Float(w) - margin - 1, p.y < Float(h) - margin - 1 else { if l == 0 { return nil }; continue }
                var h11: Float = 0, h12: Float = 0, h22: Float = 0, mean: Float = 0
                old.pixels[l].withUnsafeBufferPointer { pixels in
                    let x0 = Int(p.x), y0 = Int(p.y), a = p.x - Float(x0), b = p.y - Float(y0)
                    func value(_ x: Int, _ y: Int) -> Float {
                        let k = y * w + x
                        return (Float(pixels[k]) * (1 - a) + Float(pixels[k + 1]) * a) * (1 - b) + (Float(pixels[k + w]) * (1 - a) + Float(pixels[k + w + 1]) * a) * b
                    }
                    for v in -r...r { for u in -r...r {
                        let (x, y) = (x0 + u, y0 + v), i = value(x, y), gx = (value(x + 1, y) - value(x - 1, y)) / 2, gy = (value(x, y + 1) - value(x, y - 1)) / 2
                        patch[(v + r) * side + u + r] = [i, gx, gy]
                        (h11, h12, h22, mean) = (h11 + gx * gx, h12 + gx * gy, h22 + gy * gy, mean + i)
                    } }
                }
                mean /= Float(side * side)
                let d = h11 * h22 - h12 * h12
                guard d > 100 else { if l == 0 { return nil }; continue }
                var q = (at + 0.5) / scale - 0.5, off: Float = 0, step = SIMD2<Float>.zero
                for _ in 0..<(l == 0 ? 10 : 6) {
                    guard q.x >= margin, q.y >= margin, q.x < Float(w) - margin - 1, q.y < Float(h) - margin - 1 else { return nil }
                    var b1: Float = 0, b2: Float = 0, other: Float = 0
                    off = 0
                    new.pixels[l].withUnsafeBufferPointer { pixels in
                        let x0 = Int(q.x), y0 = Int(q.y), a = q.x - Float(x0), b = q.y - Float(y0)
                        let (c00, c10, c01, c11) = ((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b)
                        func value(_ u: Int, _ v: Int) -> Float { let k = (y0 + v) * w + x0 + u; return Float(pixels[k]) * c00 + Float(pixels[k + 1]) * c10 + Float(pixels[k + w]) * c01 + Float(pixels[k + w + 1]) * c11 }
                        for v in -r...r { for u in -r...r { other += value(u, v) } }
                        other /= Float(side * side)
                        for v in -r...r { for u in -r...r {
                            let t = patch[(v + r) * side + u + r], e = value(u, v) - other - t.x + mean
                            (b1, b2, off) = (b1 + e * t.y, b2 + e * t.z, off + abs(e))
                        } }
                    }
                    step = SIMD2(h22 * b1 - h12 * b2, h11 * b2 - h12 * b1) / d
                    q -= step
                    if simd_length_squared(step) < 1e-3 { break }
                }
                at = (q + 0.5) * scale - 0.5
                if l == 0 { isDone = simd_length_squared(step) < 0.04 && off / Float(side * side) < 12 }
            }
            return isDone ? at : nil
        }
    }

    /// Finds the pose that puts corners where they are, and tells which agree.
    private func solve(_ frame: Frame, _ pose: inout Pose, _ predicted: Pose, _ seconds: Float) -> [Bool] {
        var ata = [Double](repeating: 0, count: 36), atb = [Double](repeating: 0, count: 6)
        /// How far off a corner is, and by how much that changes with its nearness
        func off(_ corner: Corner, _ pose: Pose) -> (error: SIMD2<Float>, slope: SIMD2<Float>, p: SIMD3<Float>)? {
            let p = pose.turn * (corner.place - pose.place)
            guard p.z > 0.05 else { return nil }
            let d = pose.turn * corner.ray * (-1 / (corner.nearness * corner.nearness)), u = SIMD2(p.x, p.y) / p.z
            return (u * frame.focal + frame.center - corner.at, frame.focal * (SIMD2(d.x, d.y) - u * d.z) / p.z, p)
        }
        let noise = Self.noise * Self.noise
        func chi(_ corner: Corner, _ pose: Pose) -> Float {
            guard let (e, v, _) = off(corner, pose) else { return .infinity }
            let along = simd_dot(e, v)
            return (simd_length_squared(e) - corner.doubt * along * along / (noise + corner.doubt * simd_length_squared(v))) / noise
        }
        for round in 0..<10 {
            for k in ata.indices { ata[k] = 0 }
            for k in atb.indices { atb[k] = 0 }
            let limit: Float = round < 3 ? 64 : round < 6 ? 25 : 9
            for corner in corners {
                guard let (e, v, p) = off(corner, pose) else { continue }
                let k = corner.doubt / (noise + corner.doubt * simd_length_squared(v)), along = simd_dot(e, v), squared = (simd_length_squared(e) - k * along * along) / noise
                let weight = 1 / (noise * (1 + squared / limit) * (1 + squared / limit))
                let dx = SIMD3(frame.focal.x, 0, -frame.focal.x * p.x / p.z) / p.z, dy = SIMD3(0, frame.focal.y, -frame.focal.y * p.y / p.z) / p.z
                let (cx, cy) = (simd_cross(p, dx), simd_cross(p, dy)), jx = [cx.x, cx.y, cx.z, dx.x, dx.y, dx.z], jy = [cy.x, cy.y, cy.z, dy.x, dy.y, dy.z]
                let we = weight * (e - k * along * v)
                for a in 0..<6 {
                    let ja = SIMD2(jx[a], jy[a]), wa = weight * (ja - k * simd_dot(ja, v) * v)
                    atb[a] -= Double(jx[a] * we.x + jy[a] * we.y)
                    for b in 0..<6 { ata[a * 6 + b] += Double(wa.x * jx[b] + wa.y * jy[b]) }
                }
            }
            // The gyroscope is sure to a tenth of a degree. How fast the phone moves can change by some 10 m/s².
            let turned = simd_quatf(pose.turn * predicted.turn.transpose), angle = (turned.real < 0 ? -2 : 2) * turned.imag
            let sure = Double(1 / pow(0.0008 + 0.02 * seconds, 2)), slow = Double(1 / pow(0.002 + 10 * seconds * seconds, 2))
            let moved = pose.turn * (predicted.place - pose.place)
            // Over half a minute, the gyroscope drifts by a degree, and corners by up to 28, so it also holds the direction.
            let drifted = simd_quatf(pose.turn * frame.turn.transpose), drift = (drifted.real < 0 ? -2 : 2) * drifted.imag, steady = 1 / (0.0015 * 0.0015)
            for a in 0..<3 {
                ata[a * 7] += sure + steady
                atb[a] -= sure * Double(angle[a]) + steady * Double(drift[a])
                ata[(a + 3) * 7] += slow
                atb[a + 3] -= slow * Double(moved[a])
            }
            guard solveSymmetric(&ata, &atb, 6) else { break }
            // The camera's directions turn and shift: p' = turn * p + shift.
            let by = GossamerTracking.turn(SIMD3(atb[0], atb[1], atb[2])).columns, turn = simd_float3x3(SIMD3<Float>(by.0), SIMD3<Float>(by.1), SIMD3<Float>(by.2)), shift = SIMD3<Float>(SIMD3(atb[3], atb[4], atb[5]))
            pose.turn = turn * pose.turn
            pose.place -= pose.turn.transpose * shift
            if round > 6, simd_length(shift) < 1e-5 { break }
        }
        pose.turn = simd_float3x3(simd_quatf(pose.turn).normalized)
        let solved = pose
        return corners.map { chi($0, solved) < 9 }
    }

    /// Learns how far away a corner is from seeing it from elsewhere.
    private static func measure(_ corner: inout Corner, _ frame: Frame, _ pose: Pose) {
        // Frames from the same place would only repeat the same error.
        guard simd_distance(corner.measured, pose.place) * corner.nearness > 0.01 else { return }
        let p = pose.turn * (corner.place - pose.place), d = pose.turn * corner.ray * (-1 / (corner.nearness * corner.nearness)), u = SIMD2(p.x, p.y) / p.z
        let e = corner.at - (u * frame.focal + frame.center), v = frame.focal * (SIMD2(d.x, d.y) - u * d.z) / p.z
        let noise = 2 * Self.noise * Self.noise, sure = noise + corner.doubt * simd_length_squared(v), along = simd_dot(e, v)
        // The first guess may have been wrong altogether.
        if corner.doubt * along * along > 9 * sure * simd_length_squared(v) * corner.doubt { corner.doubt *= 9 }
        let gain = corner.doubt / (noise + corner.doubt * simd_length_squared(v))
        corner.nearness = min(max(corner.nearness + gain * along, 0.01), 10)
        corner.doubt = max(corner.doubt * (1 - gain * simd_length_squared(v)), pow(0.003 * corner.nearness, 2))
        corner.measured = pose.place
    }

    /// Adds corners where there are none yet.
    private mutating func find(_ frame: Frame, _ pose: inout Pose) {
        let w = frame.picture.width, h = frame.picture.height, cell = Self.cell, columns = w / cell, rows = h / cell
        var taken = [Bool](repeating: false, count: columns * rows)
        corners = corners.filter { corner in
            let k = min(Int(corner.at.y) / cell, rows - 1) * columns + min(Int(corner.at.x) / cell, columns - 1)
            defer { taken[k] = true }
            return !taken[k]
        }
        let near = corners.map { 1 / $0.nearness }.sorted()
        if near.count >= 20 { pose.distance = near[near.count / 2] }
        guard corners.count < Self.wanted * 3 / 4 else { return }
        var found: [(at: SIMD2<Float>, strength: Float)] = []
        frame.picture.pixels[0].withUnsafeBufferPointer { (p: UnsafeBufferPointer<UInt8>) -> Void in
            for row in 0..<rows { for column in 0..<columns where !taken[row * columns + column] {
                var best: (at: SIMD2<Float>, strength: Float) = (.zero, 150)
                for y in stride(from: max(row * cell, 8), to: min((row + 1) * cell, h - 9), by: 2) { for x in stride(from: max(column * cell, 8), to: min((column + 1) * cell, w - 9), by: 2) {
                    var a = 0, b = 0, c = 0
                    for v in stride(from: -3, through: 3, by: 2) { for u in stride(from: -3, through: 3, by: 2) {
                        let k = (y + v) * w + x + u, gx = Int(p[k + 1]) - Int(p[k - 1]), gy = Int(p[k + w]) - Int(p[k - w])
                        (a, b, c) = (a + gx * gx, b + gx * gy, c + gy * gy)
                    } }
                    let sum = Float(a + c), across = Float(a - c), both = Float(2 * b), least = (sum - (across * across + both * both).squareRoot()) / 2
                    if least > best.strength { best = (SIMD2(Float(x), Float(y)), least) }
                } }
                if best.strength > 150 { found.append(best) }
            } }
        }
        let back = pose.turn.transpose
        for new in found.sorted(by: { $0.strength > $1.strength }).prefix(Self.wanted - corners.count) {
            // As far as most others, or half or twice that
            let ray = back * SIMD3((new.at - frame.center) / frame.focal, 1), nearness = 1 / pose.distance
            corners.append(Corner(at: new.at, origin: pose.place, ray: ray, nearness: nearness, doubt: pow(0.5 * nearness, 2), measured: pose.place))
        }
        if near.count < 20, corners.count >= 20 { let all = corners.map { 1 / $0.nearness }.sorted(); pose.distance = all[all.count / 2] }
    }
}

/// From how many meters on a LiDAR picture is right. The iPhone 14 Pro's says 0.7 m or more, whatever is closer. The iPhone 17 Pro's was right from 0.15 m on, so
/// a picture that has nearer things in it comes from a LiDAR that sees them.
public func nearestToTrust(_ meters: [Float]) -> Float { meters.count { $0 < 0.6 } * 100 > meters.count ? 0 : 0.72 }

/// Half floats as floats, row by row without gaps. Infinite where they are 0 or not a number.
public func distances(_ from: UnsafeRawPointer, width: Int, height: Int, rowBytes: Int) -> [Float] {
    [Float](unsafeUninitializedCapacity: width * height) { to, count in
        for y in 0..<height {
            let row = (from + y * rowBytes).assumingMemoryBound(to: UInt16.self)
            for x in 0..<width {
                let value = Float(Float16(bitPattern: row[x]))
                to[y * width + x] = value > 0 ? value : .infinity
            }
        }
        count = width * height
    }
}
