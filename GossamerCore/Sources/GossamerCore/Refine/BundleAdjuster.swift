import Accelerate
import Foundation
import simd

/// One point of the scene as seen in several photos.
struct Track: Sendable {
    struct Observation: Sendable { var photo: Int; var position: SIMD2<Float>; var color: SIMD3<UInt8> = .zero; var feature = 0 }
    var observations: [Observation]
}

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
struct BundleAdjuster {
    /// `center` is the principal point, relative to the center of the image.
    private struct Pose { var r: simd_double3x3; var t: SIMD3<Double>; var center: SIMD2<Double> }
    /// Focal lengths, k1 and k2.
    private typealias LensValues = SIMD4<Double>
    private struct State { var poses: [Pose]; var lenses: [LensValues]; var points: [SIMD3<Double>] }

    private let template: [Camera]
    private let lensOf: [Int]
    private let bends: [Bool]
    private let isExact, isFisheye: [Bool] // Per lens
    private let rigOf: [Int]
    private let turns: [simd_double3x3]
    private let rigLens: [Int]
    private let shifts: Bool
    private let usualCenters: [SIMD2<Double>] // Per lens
    private let photos: [Int32]
    private let pixels: [SIMD2<Double>] // Relative to the image center
    private let starts: [Int]
    private var state: State

    /// `lenses` numbers each camera's lens. Lenses in `bends` have their distortion solved for, others keep it. Observations
    /// are where details appear in the photos, distortion included. Lenses in `isExact` keep all they have. `rigs` numbers the rigs from 0, and
    /// `turns` are from the rig to each camera.
    init(cameras: [Camera], lenses: [Int]? = nil, distortions: [Distortion]? = nil, bends: [Bool]? = nil, shifts: Bool = false, isExact: [Bool]? = nil, isFisheye: [Bool]? = nil, rigs: [Int]? = nil, turns: [simd_float3x3]? = nil,
         points: [SIMD3<Float>], tracks: [Track]) {
        self.shifts = shifts
        precondition(points.count == tracks.count)
        template = cameras
        let lensOf = lenses ?? [Int](repeating: 0, count: cameras.count)
        self.lensOf = lensOf
        let count = distortions?.count ?? (lensOf.max() ?? 0) + 1
        self.bends = bends ?? [Bool](repeating: false, count: count)
        self.isExact = isExact ?? [Bool](repeating: false, count: count)
        self.isFisheye = isFisheye ?? [Bool](repeating: false, count: count)
        let rigOf = rigs ?? Array(cameras.indices), own = turns?.map { t in simd_double3x3(SIMD3(t[0]), SIMD3(t[1]), SIMD3(t[2])) } ?? [simd_double3x3](repeating: matrix_identity_double3x3, count: cameras.count)
        (self.rigOf, self.turns) = (rigOf, own)
        var firsts = [Int](repeating: -1, count: (rigOf.max() ?? -1) + 1)
        for (i, rig) in rigOf.enumerated() where firsts[rig] < 0 { firsts[rig] = i }
        rigLens = firsts.map { lensOf[$0] }
        photos = tracks.flatMap { $0.observations.map { Int32($0.photo) } }
        pixels = tracks.flatMap { $0.observations.map { SIMD2<Double>($0.position - Self.middle(cameras[$0.photo])) } }
        var sum = 0, starts = [0]
        for track in tracks { sum += track.observations.count; starts.append(sum) }
        self.starts = starts
        let values = (0..<count).map { l -> LensValues in
            let own = zip(cameras, lensOf).filter { $0.1 == l }.map { SIMD2<Double>($0.0.focal) }
            let focal = own.isEmpty ? SIMD2(1, 1) : own.reduce(.zero, +) / Double(own.count), d = distortions?[l] ?? Distortion()
            return LensValues(focal.x, focal.y, Double(d.k1), Double(d.k2))
        }
        let poses = firsts.map { i in
            let camera = cameras[i], back = own[i].transpose
            return Pose(r: back * camera.matrix, t: back * SIMD3(camera.translation), center: SIMD2(camera.center - Self.middle(camera)))
        }
        usualCenters = (0..<count).map { l in
            let own = zip(poses, firsts).filter { lensOf[$0.1] == l }.map(\.0.center)
            return own.reduce(.zero, +) / Double(max(own.count, 1))
        }
        state = State(poses: poses, lenses: values, points: points.map { SIMD3($0) })
    }

    var cameras: [Camera] {
        template.indices.map { i in
            let camera = template[i], pose = state.poses[rigOf[i]], rows = (turns[i] * pose.r).transpose
            return Camera(rotation: (SIMD3(rows[0]), SIMD3(rows[1]), SIMD3(rows[2])), translation: SIMD3<Float>(turns[i] * pose.t), focal: SIMD2(state.lenses[lensOf[i]].lowHalf),
                          center: Self.middle(camera) + SIMD2(pose.center), width: camera.width, height: camera.height)
        }
    }

    private static func middle(_ camera: Camera) -> SIMD2<Float> { SIMD2(Float(camera.width), Float(camera.height)) / 2 }

    var distortions: [Distortion] { state.lenses.map { Distortion(k1: Float($0.z), k2: Float($0.w)) } }

    var points: [SIMD3<Float>] { state.points.map { SIMD3($0) } }

    /// `scale` is the error in pixels beyond which an observation starts to lose influence.
    mutating func solve(scale: Double, iterations: Int = 30, until: Double = 1e-6) {
        solve(scale: scale, iterations: iterations, until: until) { _ in }
    }

    /// Stops early once an iteration improves the result by less than the share `until`. `progress` gets the share of the
    /// iterations done, and may throw to stop.
    mutating func solve(scale: Double, iterations: Int = 30, until: Double = 1e-6, progress: (Double) throws -> Void) rethrows {
        let n = state.poses.count * size + state.lenses.count * 4, partials = (0..<Self.chunks).map { _ in Partial(n) }
        var damping = 1e-4, cost = self.cost(state, scale)
        for i in 0..<iterations {
            try progress(Double(i) / Double(iterations))
            var accepted = false, change = 0.0
            for _ in 0..<8 {
                if let next = step(scale, damping, partials) {
                    let new = self.cost(next, scale)
                    if new < cost {
                        change = (cost - new) / cost
                        (state, cost, accepted) = (next, new, true)
                        damping = max(damping / 5, 1e-10)
                        break
                    }
                }
                damping *= 6
            }
            if !accepted || change < until { break }
        }
    }

    private static let chunks = 10
    /// Unknowns per photo.
    private var size: Int { shifts ? 8 : 6 }

    /// Splits the points.
    private func parallel<T: Sendable>(_ body: @Sendable (Range<Int>) -> T) -> [T] { split(state.points.count) { body($1) } }

    private func split<T: Sendable>(_ n: Int, _ body: @Sendable (Int, Range<Int>) -> T) -> [T] {
        try! concurrentMap(Self.chunks) { body($0, n * $0 / Self.chunks..<n * ($0 + 1) / Self.chunks) }
    }

    /// Which way `p` is from a camera's axis, as far as the angle to it. Nil if it is too far behind.
    private static func angles(_ p: SIMD3<Double>) -> SIMD2<Double>? {
        let across = SIMD2(p.x, p.y), far = simd_length(across), angle = atan2(far, p.z)
        return angle < 2.6 ? across * (far > 1e-9 ? angle / far : 1 / p.z) : nil
    }

    private func cost(_ s: State, _ scale: Double) -> Double {
        let fits: [Double] = parallel { (range: Range<Int>) -> Double in
            var sum = 0.0
            for i in range {
                for o in starts[i]..<starts[i + 1] {
                    let photo = Int(photos[o]), pose = s.poses[rigOf[photo]], p = turns[photo] * (pose.r * s.points[i] + pose.t), lens = s.lenses[lensOf[photo]]
                    // A point behind a camera, or so far to the side that the distortion folds back, counts as very wrong.
                    var squared = 1e12
                    if let u = isFisheye[lensOf[photo]] ? Self.angles(p) : p.z > 1e-6 ? SIMD2(p.x, p.y) / p.z : nil {
                        let r2 = simd_length_squared(u)
                        if 1 + r2 * (3 * lens.z + 5 * lens.w * r2) > 0.1 {
                            squared = simd_length_squared(lens.lowHalf * u * (1 + r2 * (lens.z + r2 * lens.w)) + pose.center - pixels[o])
                        }
                    }
                    sum += log1p(squared / (scale * scale))
                }
            }
            return sum
        }
        let shift = zip(s.poses, rigLens).reduce(0.0) { $0 + simd_length_squared($1.0.center - usualCenters[$1.1]) } / (usualShift * usualShift)
        return fits.reduce(0, +) + shift + s.lenses.reduce(0.0) { $0 + ($1.z * $1.z + $1.w * $1.w) / (Self.usualBend * Self.usualBend) }
    }

    /// Keeps principal points close to those of the lens's other photos where a photo says little about it.
    private var usualShift: Double { 0.01 * Double(max(template[0].width, template[0].height)) }

    /// Keeps distortion small where few photos say anything about it.
    private static let usualBend = 0.2

    /// Sums over a share of the points. Rows and columns are 6 per camera (turn, shift), then 4 per lens. Reused by all
    /// iterations, because getting this much fresh memory each time takes as long as filling it.
    private final class Partial: @unchecked Sendable {
        var s, b: [Double]
        init(_ n: Int) { (s, b) = ([Double](repeating: 0, count: n * n), [Double](repeating: 0, count: n)) }

        func clear() {
            s.withUnsafeMutableBufferPointer { $0.update(repeating: 0) }
            b.withUnsafeMutableBufferPointer { $0.update(repeating: 0) }
        }
    }

    private typealias Half = (SIMD3<Double>, SIMD3<Double>) // Rows for x and y

    private func step(_ scale: Double, _ damping: Double, _ partials: [Partial]) -> State? {
        let size = size, first = state.poses.count * size, n = first + state.lenses.count * 4
        // Per observation: derivatives of x and y, already weighted, by turn, shift and point.
        struct Row { var turn, shift, point, center: Half; var lens: (LensValues, LensValues); var error: SIMD2<Double> }
        @Sendable func row(_ o: Int, _ x: SIMD3<Double>) -> Row? {
            let photo = Int(photos[o]), pose = state.poses[rigOf[photo]], own = pose.r * x + pose.t, p = turns[photo] * own, l = lensOf[photo], lens = state.lenses[l]
            guard let u = isFisheye[l] ? Self.angles(p) : p.z > 1e-6 ? SIMD2(p.x, p.y) / p.z : nil else { return nil }
            let r2 = simd_length_squared(u), bend = 1 + r2 * (lens.z + r2 * lens.w), f = lens.lowHalf
            guard 1 + r2 * (3 * lens.z + 5 * lens.w * r2) > 0.1 else { return nil }
            let error = f * u * bend + pose.center - pixels[o], w = (1 / (1 + simd_length_squared(error) / (scale * scale))).squareRoot()
            // How the bent ray follows the straight one
            let g = 2 * (lens.z + 2 * lens.w * r2), xx = f.x * (bend + g * u.x * u.x), yy = f.y * (bend + g * u.y * u.y), xy = g * u.x * u.y
            var dx = SIMD3(xx, f.x * xy, -xx * u.x - f.x * xy * u.y) * (w / p.z), dy = SIMD3(f.y * xy, yy, -f.y * xy * u.x - yy * u.y) * (w / p.z)
            if isFisheye[l] {
                let across2 = p.x * p.x + p.y * p.y, all = across2 + p.z * p.z
                let s = across2 > 1e-18 ? atan2(across2.squareRoot(), p.z) / across2.squareRoot() : 1 / p.z, q = across2 > 1e-8 * all ? (p.z / all - s) / across2 : -2 / (3 * p.z * p.z * p.z)
                let ux = SIMD3(s + q * p.x * p.x, q * p.x * p.y, -p.x / all), uy = SIMD3(q * p.x * p.y, s + q * p.y * p.y, -p.y / all) // How the angles follow the point
                (dx, dy) = ((xx * ux + f.x * xy * uy) * w, (f.y * xy * ux + yy * uy) * w)
            }
            let level = turns[photo].transpose, (across, down) = (level * dx, level * dy) // By the rig
            let back = pose.r.transpose, k = bends[l] ? w * r2 : 0, free = isExact[l] ? 0 : w
            return Row(turn: (simd_cross(own, across), simd_cross(own, down)), shift: (across, down), point: (back * across, back * down), center: (SIMD3(free, 0, 0), SIMD3(0, free, 0)),
                       lens: (LensValues(u.x * bend * free, 0, f.x * u.x * k, f.x * u.x * k * r2), LensValues(0, u.y * bend * free, f.y * u.y * k, f.y * u.y * k * r2)), error: error * w)
        }
        @Sendable func outer(_ a: Half, _ b: Half) -> simd_double3x3 { // a transposed times b, column by column
            simd_double3x3(columns: (a.0 * b.0.x + a.1 * b.1.x, a.0 * b.0.y + a.1 * b.1.y, a.0 * b.0.z + a.1 * b.1.z))
        }
        @Sendable func pointBlock(_ rows: [Row]) -> (inverse: simd_double3x3, gradient: SIMD3<Double>)? {
            var c = simd_double3x3(0), g = SIMD3<Double>.zero
            for r in rows { c += outer(r.point, r.point); g += r.point.0 * r.error.x + r.point.1 * r.error.y }
            for k in 0..<3 { c[k][k] += damping * c[k][k] + 1e-12 }
            let inverse = c.inverse
            return inverse[0][0].isFinite ? (inverse, g) : nil
        }

        _ = split(state.points.count) { chunk, range in
            let partial = partials[chunk]
            partial.clear()
            partial.s.withUnsafeMutableBufferPointer { s in
                partial.b.withUnsafeMutableBufferPointer { b in
                    func add(_ m: simd_double3x3, _ i: Int, _ j: Int, _ height: Int = 3, _ width: Int = 3) {
                        for r in 0..<height { for c in 0..<width { s[(i + r) * n + j + c] += m[c][r] } }
                    }
                    func add(_ v: SIMD3<Double>, _ i: Int, _ height: Int = 3) { for k in 0..<height { b[i + k] += v[k] } }
                    var rows: [Row] = [], places: [Int] = [], glass: [Int] = [], e: [(simd_double3x3, simd_double3x3, simd_double3x3)] = []
                    // Lenses times the point, one column per lens value. Most points are seen through one lens.
                    var seen: [(at: Int, rows: simd_double4x3)] = [], reduced = seen
                    for i in range {
                        rows.removeAll(keepingCapacity: true); places.removeAll(keepingCapacity: true); glass.removeAll(keepingCapacity: true); e.removeAll(keepingCapacity: true)
                        seen.removeAll(keepingCapacity: true); reduced.removeAll(keepingCapacity: true)
                        for o in starts[i]..<starts[i + 1] {
                            if let r = row(o, state.points[i]) { rows.append(r); places.append(rigOf[Int(photos[o])] * size); glass.append(lensOf[Int(photos[o])]) }
                        }
                        guard rows.count >= 2, let (inverse, g) = pointBlock(rows) else { continue }
                        for ((r, at), l) in zip(zip(rows, places), glass) {
                            let lens = first + l * 4
                            if !seen.contains(where: { $0.at == lens }) { seen.append((lens, simd_double4x3(0))) }
                            let own = seen.firstIndex { $0.at == lens }!
                            let turnShift = outer(r.turn, r.shift)
                            add(outer(r.turn, r.turn), at, at)
                            add(turnShift, at, at + 3)
                            add(turnShift.transpose, at + 3, at)
                            add(outer(r.shift, r.shift), at + 3, at + 3)
                            if shifts {
                                add(outer(r.center, r.turn), at + 6, at, 2)
                                add(outer(r.center, r.shift), at + 6, at + 3, 2)
                                add(outer(r.center, r.center), at + 6, at + 6, 2, 2)
                                add(-(r.center.0 * r.error.x + r.center.1 * r.error.y), at + 6, 2)
                                for m in 0..<4 { for k in 0..<2 { s[(at + 6 + k) * n + lens + m] += r.center.0[k] * r.lens.0[m] + r.center.1[k] * r.lens.1[m] } }
                            }
                            for m in 0..<4 {
                                let (lx, ly) = (r.lens.0[m], r.lens.1[m])
                                for k in 0..<3 {
                                    s[(at + k) * n + lens + m] += r.turn.0[k] * lx + r.turn.1[k] * ly
                                    s[(at + 3 + k) * n + lens + m] += r.shift.0[k] * lx + r.shift.1[k] * ly
                                }
                                for k in 0..<4 { s[(lens + m) * n + lens + k] += lx * r.lens.0[k] + ly * r.lens.1[k] }
                                b[lens + m] -= lx * r.error.x + ly * r.error.y
                                seen[own].rows[m] += lx * r.point.0 + ly * r.point.1
                            }
                            add(-(r.turn.0 * r.error.x + r.turn.1 * r.error.y), at)
                            add(-(r.shift.0 * r.error.x + r.shift.1 * r.error.y), at + 3)
                            e.append((outer(r.turn, r.point), outer(r.shift, r.point), outer(r.center, r.point)))
                        }
                        let solved = inverse * g
                        for lens in seen { reduced.append((lens.at, inverse * lens.rows)) }
                        for (a, at) in zip(e, places) {
                            let w = (a.0 * inverse, a.1 * inverse)
                            for (c, to) in zip(e, places) where to <= at { // The solver reads only the lower half
                                let (t0, t1) = (c.0.transpose, c.1.transpose)
                                add(-(w.0 * t0), at, to); add(-(w.0 * t1), at, to + 3)
                                add(-(w.1 * t0), at + 3, to); add(-(w.1 * t1), at + 3, to + 3)
                                if shifts {
                                    let center = a.2 * inverse, t2 = c.2.transpose
                                    add(-(center * t0), at + 6, to, 2); add(-(center * t1), at + 6, to + 3, 2); add(-(center * t2), at + 6, to + 6, 2, 2)
                                    add(-(w.0 * t2), at, to + 6, 3, 2); add(-(w.1 * t2), at + 3, to + 6, 3, 2)
                                }
                            }
                            for lens in reduced {
                                for m in 0..<4 {
                                    let top = a.0 * lens.rows[m], bottom = a.1 * lens.rows[m]
                                    for k in 0..<3 { s[(at + k) * n + lens.at + m] -= top[k]; s[(at + 3 + k) * n + lens.at + m] -= bottom[k] }
                                    if shifts { let center = a.2 * lens.rows[m]; for k in 0..<2 { s[(at + 6 + k) * n + lens.at + m] -= center[k] } }
                                }
                            }
                            add(a.0 * solved, at)
                            add(a.1 * solved, at + 3)
                            if shifts { add(a.2 * solved, at + 6, 2) }
                        }
                        for x in seen {
                            for m in 0..<4 {
                                for y in reduced { for k in 0..<4 { s[(x.at + m) * n + y.at + k] -= simd_dot(x.rows[m], y.rows[k]) } }
                                b[x.at + m] += simd_dot(x.rows[m], solved)
                            }
                        }
                    }
                }
            }
        }
        // The first one becomes the total, which is taken out of it and put back so that nothing is copied.
        let total = partials[0]
        var s = total.s, b = total.b
        (total.s, total.b) = ([], [])
        defer { (total.s, total.b) = (s, b) }
        s.withUnsafeMutableBufferPointer { s in
            nonisolated(unsafe) let sum = s.baseAddress!
            _ = split(n) { _, rows in
                let start = rows.lowerBound * n
                for other in partials.dropFirst() {
                    other.s.withUnsafeBufferPointer { vDSP_vaddD(sum + start, 1, $0.baseAddress! + start, 1, sum + start, 1, vDSP_Length(rows.count * n)) }
                }
            }
        }
        for other in partials.dropFirst() { for i in 0..<n { b[i] += other.b[i] } }
        for l in first..<n { for i in 0..<first { s[l * n + i] = s[i * n + l] } }
        for l in state.lenses.indices {
            for m in 2..<4 {
                let i = first + l * 4 + m, weight = scale * scale / (Self.usualBend * Self.usualBend)
                s[i * n + i] += weight
                if bends[l] { b[i] -= weight * state.lenses[l][m] }
            }
        }
        if shifts {
            let weight = scale * scale / (usualShift * usualShift)
            for p in state.poses.indices { for k in 0..<2 {
                let i = p * size + 6 + k
                s[i * n + i] += weight
                b[i] -= weight * (state.poses[p].center[k] - usualCenters[rigLens[p]][k])
            } }
        }
        // Position, rotation and size of the whole scene are free; damping holds them.
        for i in 0..<n { s[i * n + i] += damping * s[i * n + i] + 1e-9 }
        guard solveSymmetric(&s, &b, n) else { return nil }

        let solution = b
        var next = state
        for l in next.lenses.indices {
            for m in 0..<4 { next.lenses[l][m] += b[first + l * 4 + m] }
            guard next.lenses[l].x > 0, next.lenses[l].y > 0 else { return nil }
        }
        for i in next.poses.indices {
            let j = i * size, r = turn(SIMD3(b[j], b[j + 1], b[j + 2]))
            next.poses[i] = Pose(r: r * state.poses[i].r, t: r * state.poses[i].t + SIMD3(b[j + 3], b[j + 4], b[j + 5]), center: state.poses[i].center)
            if shifts { next.poses[i].center += SIMD2(b[j + 6], b[j + 7]) }
        }
        next.points = parallel { range in
            var rows: [Row] = [], places: [Int] = []
            return range.map { i -> SIMD3<Double> in
                let x = state.points[i]
                rows.removeAll(keepingCapacity: true); places.removeAll(keepingCapacity: true)
                for o in starts[i]..<starts[i + 1] { if let r = row(o, x) { rows.append(r); places.append(Int(photos[o])) } }
                guard rows.count >= 2, let (inverse, g) = pointBlock(rows) else { return x }
                var right = -g
                for (r, photo) in zip(rows, places) {
                    let at = rigOf[photo] * size, lens = first + lensOf[photo] * 4
                    let change = LensValues(solution[lens], solution[lens + 1], solution[lens + 2], solution[lens + 3])
                    let w = SIMD3(solution[at], solution[at + 1], solution[at + 2]), v = SIMD3(solution[at + 3], solution[at + 4], solution[at + 5])
                    let c = shifts ? SIMD3(solution[at + 6], solution[at + 7], 0) : .zero
                    let dx = simd_dot(r.turn.0, w) + simd_dot(r.shift.0, v) + (r.lens.0 * change).sum() + simd_dot(r.center.0, c)
                    let dy = simd_dot(r.turn.1, w) + simd_dot(r.shift.1, v) + (r.lens.1 * change).sum() + simd_dot(r.center.1, c)
                    right -= r.point.0 * dx + r.point.1 * dy
                }
                return x + inverse * right
            }
        }.flatMap { $0 }
        return next
    }
}

/// Solves a x = b for a symmetric positive definite n x n matrix, of which it reads the lower half, leaving x in `b`. False if it is not positive definite.
func solveSymmetric(_ a: inout [Double], _ b: inout [Double], _ n: Int) -> Bool {
    let block = 64
    var panel: [Double] = [], product: [Double] = []
    let factored = a.withUnsafeMutableBufferPointer { a -> Bool in
        for start in stride(from: 0, to: n, by: block) {
            let end = min(start + block, n), size = end - start, rest = n - end
            for j in start..<end {
                var d = a[j * n + j]
                for k in start..<j { d -= a[j * n + k] * a[j * n + k] }
                guard d > 0, d.isFinite else { return false }
                let root = d.squareRoot()
                a[j * n + j] = root
                for i in j + 1..<max(end, j + 1) {
                    var v = a[i * n + j]
                    for k in start..<j { v -= a[i * n + k] * a[j * n + k] }
                    a[i * n + j] = v / root
                }
            }
            guard rest > 0 else { continue }
            // Below the block: L21 = A21 L11^-T, then A22 -= L21 L21^T.
            nonisolated(unsafe) let all = a.baseAddress!
            let bands = max(1, min(rest / 32, 16))
            DispatchQueue.concurrentPerform(iterations: bands) { band in
                for i in end + rest * band / bands..<end + rest * (band + 1) / bands {
                    for j in start..<end {
                        var v = all[i * n + j]
                        for k in start..<j { v -= all[i * n + k] * all[j * n + k] }
                        all[i * n + j] = v / all[j * n + j]
                    }
                }
            }
            panel = []
            panel.reserveCapacity(rest * size)
            for i in end..<n { panel += a[i * n + start..<i * n + end] }
            var turned = [Double](repeating: 0, count: rest * size)
            vDSP_mtransD(panel, 1, &turned, 1, vDSP_Length(size), vDSP_Length(rest))
            if product.count < rest * rest { product = [Double](repeating: 0, count: rest * rest) }
            vDSP_mmulD(panel, 1, turned, 1, &product, 1, vDSP_Length(rest), vDSP_Length(rest), vDSP_Length(size))
            product.withUnsafeBufferPointer { p in
                for i in 0..<rest {
                    let row = a.baseAddress! + (end + i) * n + end
                    vDSP_vsubD(p.baseAddress! + i * rest, 1, row, 1, row, 1, vDSP_Length(i + 1))
                }
            }
        }
        return true
    }
    guard factored else { return false }
    for i in 0..<n {
        for k in 0..<i { b[i] -= a[i * n + k] * b[k] }
        b[i] /= a[i * n + i]
    }
    for i in (0..<n).reversed() {
        b[i] /= a[i * n + i]
        for k in 0..<i { b[k] -= a[i * n + k] * b[i] }
    }
    return true
}
