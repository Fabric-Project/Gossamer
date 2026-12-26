import Accelerate
import Foundation
import simd

/// Makes approximate cameras exact where there are only a few, far apart, that all look at the same place.
///
/// Things look different from 50 degrees to the side, and few details can be told from all others. But the approximate cameras say on
/// which line of the other photo each must be. Comparing only what lies near that line finds many more, and better cameras narrow it down.
///
/// Most of what matches lies on the floor, and a single plane says little about lenses. So its flatness is used as well, and whoever moves
/// about above it is matched at several moments. Off the floor a third camera must agree, for about half of those matches are wrong.
struct FixedCameraRefiner {
    /// Two features of one moment. The first moment is the empty room.
    struct Match: Hashable { var moment, a, b: Int }
    struct Result {
        var cameras: [Camera]
        var distortions: [Distortion]
        var pairs: [(Int, Int)]
        var matches: [[Match]]
    }

    /// How far from its line a detail may be in pixels, and the error from which the solver doubts it.
    private static let early: [(band: Double, scale: Double)] = [(50, 8), (25, 4), (12, 2)]
    /// With the floor and the other moments
    private static let late: [(band: Double, scale: Double)] = [(16, 2), (12, 1), (8, 1), (6, 0.5), (4, 0.5), (4, 0.5)]
    /// How far in pixels the floor is from flat
    private static let flatness = 2.0
    private static let thirdSimilarity: Float = 0.6
    /// Least cosine between descriptors, and the largest share of the distance to the runner-up.
    private static let similarity: Float = 0.75, ratio: Float = 0.7

    /// Per camera: turn (3), move (3), focal length (2), distortion (2). Then what all have in common: focal length, distortion (2).
    private static let own = 10, common = 3
    /// How far each is expected to be off. Cameras for one scene are mostly alike, but not exactly.
    private static let doubts: [Double] = [0.05, 0.05, 0.05, 0.2, 0.2, 0.2, 0.005, 0.002, 0.003, 0.003]
    private static let commonDoubts: [Double] = [0.05, 0.05, 0.05]

    private struct Lens { var rotation: simd_double3x3; var position: SIMD3<Double>; var focal, center, bend: SIMD2<Double> }

    private let features: [[Features]], candidates: [[Camera]]
    // Of the guess that is being tried
    private var start: [Lens] = [], guesses: [Camera] = [], pairs: [(Int, Int)] = []
    private let pixels: [[[SIMD2<Double>]]] // Per moment and camera
    private(set) var log: [String] = []

    /// Every one of the `guesses` has all cameras, in pixels of the photos in which the features were found. Features are listed per moment
    /// and camera.
    init(_ guesses: [[Camera]], features: [[Features]]) {
        (candidates, self.features) = (guesses, features)
        pixels = features.map { $0.map { $0.positions.map { SIMD2<Double>($0) } } }
    }

    private mutating func begin(_ guesses: [Camera]) {
        self.guesses = guesses
        // The farthest two cameras are 1 apart, and the first one is the origin.
        let origin = SIMD3<Double>(guesses[0].position), all = guesses.map { SIMD3<Double>($0.position) - origin }
        let unit = 1 / max(all.flatMap { a in all.map { simd_distance(a, $0) } }.max()!, 1e-9)
        // Guesses of the focal length scatter more than cameras do.
        let focals = guesses.map { Double($0.focal.x + $0.focal.y) / 2 / Double($0.width) }, usual = focals.sorted()[focals.count / 2]
        let isOne = focals.allSatisfy { abs($0 / usual - 1) < 0.15 }, mean = focals.reduce(0, +) / Double(focals.count)
        start = guesses.indices.map { i in
            Lens(rotation: guesses[i].matrix, position: all[i] * unit, focal: SIMD2(repeating: (isOne ? mean : focals[i]) * Double(guesses[i].width)),
                 center: SIMD2(guesses[i].center), bend: .zero)
        }
        pairs = guesses.indices.flatMap { i in (i + 1..<max(guesses.count, i + 1)).map { (i, $0) } }
            .filter { simd_dot(guesses[$0.0].rotation.2, guesses[$0.1].rotation.2) > -0.7 } // Opposite sides show nothing in common
    }

    /// Few guesses are good enough to end up at the right cameras, and any may be the one. Wrong cameras fit the floor but nothing else, so
    /// the right ones let the most matches agree.
    mutating func refine(_ progress: (Double) throws -> Void = { _ in }) throws -> Result {
        var tried: [(guess: Int, count: Int)] = [], failure: (any Error)?
        for i in candidates.indices {
            try progress(0.5 * Double(i) / Double(candidates.count))
            begin(candidates[i])
            do { tried.append((i, try refine(quick: true).count)) } catch { failure = error }
        }
        log.append("guesses tried: " + tried.map { "\($0.guess): \($0.count)" }.joined(separator: ", ") + " matches off the floor")
        var best: (result: Result, count: Int)?
        for (k, (i, _)) in tried.sorted(by: { ($0.count, $1.guess) > ($1.count, $0.guess) }).prefix(3).enumerated() {
            try progress(0.5 + 0.5 * Double(k) / 3)
            begin(candidates[i])
            guard let now = try? refine(quick: false) else { continue }
            log.append("guess \(i): \(now.count) matches off the floor")
            if now.count > best?.count ?? -1 { best = now }
        }
        guard let best else { throw failure ?? GossamerError.scene("Gossamer couldn't work out where these cameras stood") }
        return best.result
    }

    /// With `quick`, only finds out how good the guess is.
    private mutating func refine(quick: Bool) throws -> (result: Result, count: Int) {
        let shared = start.count * Self.own, some = max(features.count / 6, 1), moments = features.indices.filter { !quick || $0 == 0 || $0 % some == 1 % some }
        let rounds = Self.early + (quick ? [(16, 2), (8, 1)] : Self.late)
        var x = [Double](repeating: 0, count: shared + Self.common), matches: [[Match]] = []
        func note(_ band: Double, _ text: String) {
            let now = lenses(x), off = zip(pairs, matches).flatMap { errors(now, $0, $1) }.map(abs).sorted()
            log.append("within \(Int(band)) px\(text): " + zip(pairs, matches).map { "\($0.0)-\($0.1) \($1.count)" }.joined(separator: ", ")
                       + String(format: "; median error %.2f px, focal x%.3f, distortion %.4f %.4f", off[off.count / 2], exp(x[shared]), x[shared + 1], x[shared + 2]))
        }
        var plane: SIMD3<Double>?
        for (k, (band, scale)) in rounds.enumerated() {
            let now = lenses(x), isLate = k >= Self.early.count
            if k == 1 { plane = floor(now, matches) }
            if isLate {
                let all = try moments.map { try match(now, moment: $0, band: band) }
                matches = try confirm(now, pairs.indices.map { k in all.flatMap { $0[k] } }, plane: plane, within: max(band / 2, 3))
            } else {
                matches = try match(now, moment: 0, band: band)
            }
            guard matches.map(\.count).reduce(0, +) >= 50 else { throw GossamerError.scene("Gossamer couldn't work out where these cameras stood. Each needs to show much of what the others do") }
            // The focal length stays about where it started until there is more than the floor.
            var from = x
            if let plane { from += [plane.x, plane.y, plane.z] }
            let solved = solve(from, matches, scale: scale, flat: plane != nil, focalDoubt: isLate ? Self.commonDoubts[0] : 0.005)
            x = Array(solved.prefix(shared + Self.common))
            if plane != nil { plane = SIMD3(solved[shared + 3], solved[shared + 4], solved[shared + 5]) }
            let floor = plane.map { onFloor(lenses(x), matches, $0, within: 6).joined().count { $0 } } ?? 0, moving = matches.joined().count { $0.moment > 0 }
            if !quick { note(band, ", \(floor) on the floor, \(moving) moving") }
        }
        var off = matches.map(\.count).reduce(0, +)
        if let plane { off -= onFloor(lenses(x), matches, plane, within: 6).joined().count { $0 } }
        let found = lenses(x)
        return (Result(cameras: found.indices.map { i in
            let r = found[i].rotation.transpose, t = -(found[i].rotation * found[i].position)
            var camera = guesses[i]
            (camera.rotation, camera.translation, camera.focal) = ((SIMD3(r[0]), SIMD3(r[1]), SIMD3(r[2])), SIMD3(t), SIMD2(found[i].focal))
            return camera
        }, distortions: found.map { Distortion(k1: Float($0.bend.x), k2: Float($0.bend.y)) }, pairs: pairs, matches: matches), off)
    }

    private func lenses(_ x: [Double]) -> [Lens] {
        let shared = start.count * Self.own
        return start.indices.map { i in
            let p = i * Self.own
            var lens = start[i]
            if i > 0 {
                lens.rotation = turn(SIMD3(x[p], x[p + 1], x[p + 2])) * lens.rotation
                lens.position += SIMD3(x[p + 3], x[p + 4], x[p + 5])
            }
            lens.focal *= SIMD2(exp(x[shared] + x[p + 6] + x[p + 7]), exp(x[shared] + x[p + 6] - x[p + 7]))
            lens.bend = SIMD2(x[shared + 1] + x[p + 8], x[shared + 2] + x[p + 9])
            return lens
        }
    }

    /// The direction from which light came to a pixel, with z = 1.
    private static func ray(_ lens: Lens, _ pixel: SIMD2<Double>) -> SIMD3<Double> {
        let bent = (pixel - lens.center) / lens.focal, target = simd_length(bent)
        guard target > 1e-12 else { return [0, 0, 1] }
        var r = target
        for _ in 0..<5 {
            let r2 = r * r
            r -= (r * (1 + r2 * (lens.bend.x + r2 * lens.bend.y)) - target) / max(1 + r2 * (3 * lens.bend.x + r2 * 5 * lens.bend.y), 0.1)
        }
        return SIMD3(bent * (r / target), 1)
    }

    /// Takes a ray of `a` to the line in `b` where the same thing must be.
    private static func essential(_ a: Lens, _ b: Lens) -> simd_double3x3 {
        let r = b.rotation * a.rotation.transpose, t = b.rotation * (a.position - b.position)
        return simd_double3x3(columns: (simd_cross(t, r[0]), simd_cross(t, r[1]), simd_cross(t, r[2])))
    }

    /// Distance in pixels between a match and the nearest one that these cameras allow (Sampson's approximation).
    private func errors(_ lenses: [Lens], _ pair: (Int, Int), _ matches: [Match]) -> [Double] {
        let (a, b) = (lenses[pair.0], lenses[pair.1]), e = Self.essential(a, b), back = e.transpose
        return matches.map { m in
            let p = Self.ray(a, pixels[m.moment][pair.0][m.a]), q = Self.ray(b, pixels[m.moment][pair.1][m.b]), l = e * p, k = back * q
            let u = SIMD2(l.x, l.y) / b.focal, v = SIMD2(k.x, k.y) / a.focal
            return simd_dot(q, l) / max(simd_length_squared(u) + simd_length_squared(v), 1e-30).squareRoot()
        }
    }

    /// Levenberg-Marquardt with a Cauchy loss. If `flat`, the last three values of `from` are the floor.
    private func solve(_ from: [Double], _ matches: [[Match]], scale: Double, flat: Bool = false, focalDoubt: Double) -> [Double] {
        let n = from.count, count = start.count, shared = count * Self.own
        var doubts = (0..<n).map { $0 < shared ? Self.doubts[$0 % Self.own] : $0 < shared + Self.common ? Self.commonDoubts[$0 - shared] : 1e3 }
        doubts[shared] = focalDoubt
        let still = matches.map { $0.filter { $0.moment == 0 } }
        /// Of one pair of cameras. The rest of them don't matter to it.
        @Sendable func residuals(_ x: [Double], _ k: Int) -> [Double] {
            let lenses = lenses(x)
            var all = errors(lenses, pairs[k], matches[k]).map { $0 / scale }
            if flat { all += overFloor(lenses, pairs[k], still[k], SIMD3(x[n - 3], x[n - 2], x[n - 1])).map { $0 / Self.flatness } }
            return all
        }
        /// Keeps the unit, for the matches say nothing about it.
        let far = start.indices.max { simd_length(start[$0].position) < simd_length(start[$1].position) }!, unit = simd_length(start[far].position)
        func size(_ x: [Double]) -> Double { (simd_length(start[far].position + SIMD3(x[far * Self.own + 3], x[far * Self.own + 4], x[far * Self.own + 5])) - unit) * 1e4 }
        func cost(_ r: [[Double]], _ x: [Double]) -> Double {
            var sum = pow(size(x), 2)
            for k in x.indices { sum += pow(x[k] / doubts[k], 2) }
            for list in r { for e in list { sum += log1p(e * e) } }
            return sum
        }
        func all(_ x: [Double]) -> [[Double]] { try! concurrentMap(pairs.count) { residuals(x, $0) } }
        var x = from, r = all(x), best = cost(r, x), damping = 1e-3
        for _ in 0..<60 {
            let now = (x, r), h = 1e-6
            // Each pair depends on its two cameras, and on what all share.
            let parts = try! concurrentMap(pairs.count) { k -> (used: [Int], a: [Double], b: [Double]) in
                let used = [pairs[k].0, pairs[k].1].flatMap { Array($0 * Self.own..<($0 + 1) * Self.own) } + Array(shared..<n), m = used.count, r = now.1[k]
                guard !r.isEmpty else { return (used, [], []) }
                let weights = r.map { 1 / (1 + $0 * $0) }
                let slopes = used.map { j -> [Double] in
                    var nudged = now.0
                    nudged[j] += h
                    return vDSP.divide(vDSP.subtract(residuals(nudged, k), r), h)
                }
                var a = [Double](repeating: 0, count: m * m), b = [Double](repeating: 0, count: m)
                for i in 0..<m {
                    let weighted = vDSP.multiply(slopes[i], weights)
                    b[i] = vDSP.dot(weighted, r)
                    for j in 0...i { a[i * m + j] = vDSP.dot(weighted, slopes[j]); a[j * m + i] = a[i * m + j] }
                }
                return (used, a, b)
            }
            var sum = [Double](repeating: 0, count: n * n), slope = [Double](repeating: 0, count: n)
            for part in parts where !part.b.isEmpty {
                for (i, p) in part.used.enumerated() {
                    slope[p] += part.b[i]
                    for (j, q) in part.used.enumerated() { sum[p * n + q] += part.a[i * part.used.count + j] }
                }
            }
            let direction = simd_normalize(start[far].position + SIMD3(x[far * Self.own + 3], x[far * Self.own + 4], x[far * Self.own + 5])) * 1e4, off = size(x)
            for i in 0..<3 {
                slope[far * Self.own + 3 + i] += direction[i] * off
                for j in 0..<3 { sum[(far * Self.own + 3 + i) * n + far * Self.own + 3 + j] += direction[i] * direction[j] }
            }
            for k in 0..<n {
                sum[k * n + k] += 1 / (doubts[k] * doubts[k])
                slope[k] += x[k] / (doubts[k] * doubts[k])
            }
            var change = 0.0
            for _ in 0..<8 {
                var a = sum, b = slope.map { -$0 }
                for k in 0..<n { a[k * n + k] *= 1 + damping }
                if solveSymmetric(&a, &b, n) {
                    let next = vDSP.add(x, b), new = all(next), value = cost(new, next)
                    if value < best {
                        change = (best - value) / best
                        (x, r, best) = (next, new, value)
                        damping = max(damping / 5, 1e-9)
                        break
                    }
                }
                damping *= 6
            }
            if change < 1e-5 { break }
        }
        return x
    }

    /// Details that are each other's most similar one among those near their line.
    private func match(_ lenses: [Lens], moment: Int, band: Double) throws -> [[Match]] {
        let features = features[moment], pixels = pixels[moment], rays = try concurrentMap(lenses.count) { i in pixels[i].map { Self.ray(lenses[i], $0) } }
        return try pairs.map { i, j in
            let (a, b) = (lenses[i], lenses[j]), e = Self.essential(a, b), size = Features.descriptorSize
            // In pixels without distortion
            let there = rays[j].map { SIMD2($0.x, $0.y) * b.focal }
            let forward = try concurrentMap(rays[i].count) { k -> (b: Int, best: Float, second: Float) in
                let l = e * rays[i][k], side = SIMD2(l.x, l.y) / b.focal, length = simd_length(side), normal = side / length, offset = l.z / length
                var near: [(Int, Float)] = [], best = (-1, Float(-1))
                features[i].descriptors.withUnsafeBufferPointer { p in features[j].descriptors.withUnsafeBufferPointer { q in
                    for m in there.indices where abs(simd_dot(normal, there[m]) + offset) < band {
                        let value = Self.similarity(p.baseAddress! + k * size, q.baseAddress! + m * size)
                        near.append((m, value))
                        if value > best.1 { best = (m, value) }
                    }
                } }
                guard best.0 >= 0 else { return (-1, -1, -1) }
                // The same detail is often found twice in one place.
                let second = near.reduce(Float(-1)) { $1.1 > $0 && simd_distance_squared(there[$1.0], there[best.0]) > 64 ? $1.1 : $0 }
                return (best.0, best.1, second)
            }
            var back = [(a: Int, best: Float)](repeating: (-1, -1), count: there.count)
            for (k, f) in forward.enumerated() where f.b >= 0 && f.best > back[f.b].best { back[f.b] = (k, f.best) }
            var used = Set<SIMD4<Int32>>()
            return forward.indices.compactMap { k -> Match? in
                let f = forward[k]
                guard f.b >= 0, f.best > Self.similarity, back[f.b].a == k, (2 - 2 * f.best).squareRoot() < Self.ratio * (2 - 2 * f.second).squareRoot(),
                      Self.isInFront(a, b, rays[i][k], rays[j][f.b]) else { return nil }
                let place = SIMD4<Int32>(SIMD4(lowHalf: pixels[i][k], highHalf: pixels[j][f.b]) / 3)
                return used.insert(place).inserted ? Match(moment: moment, a: k, b: f.b) : nil
            }
        }
    }

    // MARK: The floor and the third camera

    /// Where two rays come closest.
    private static func meet(_ a: Lens, _ b: Lens, _ p: SIMD3<Double>, _ q: SIMD3<Double>) -> SIMD3<Double> {
        let u = simd_normalize(a.rotation.transpose * p), v = simd_normalize(b.rotation.transpose * q), w = b.position - a.position
        let uv = simd_dot(u, v), d = max(1 - uv * uv, 1e-9), s = (simd_dot(u, w) - uv * simd_dot(v, w)) / d, t = (uv * simd_dot(u, w) - simd_dot(v, w)) / d
        return (a.position + s * u + b.position + t * v) / 2
    }

    /// The plane that holds the most points, as the vector n for which n x = 1 on it. Nil if less than a third are on it.
    private func floor(_ lenses: [Lens], _ matches: [[Match]]) -> SIMD3<Double>? {
        let points = zip(pairs, matches).flatMap { pair, list in
            list.map { Self.meet(lenses[pair.0], lenses[pair.1], Self.ray(lenses[pair.0], pixels[$0.moment][pair.0][$0.a]), Self.ray(lenses[pair.1], pixels[$0.moment][pair.1][$0.b])) }
        }
        var random = SeededRandom(state: 0), best = (count: 0, plane: SIMD3<Double>.zero)
        for _ in 0..<2000 {
            let three = (0..<3).map { _ in points.randomElement(using: &random)! }
            let m = simd_double3x3(rows: three)
            guard abs(m.determinant) > 1e-9 else { continue }
            let n = m.inverse * SIMD3(1, 1, 1), limit = 0.015 * simd_length(n)
            let count = points.count { abs(simd_dot($0, n) - 1) < limit }
            if count > best.count { best = (count, n) }
        }
        return best.count * 3 > points.count ? best.plane : nil
    }

    /// Distance in pixels between each match and where it would be if it were on the floor.
    private func overFloor(_ lenses: [Lens], _ pair: (Int, Int), _ matches: [Match], _ plane: SIMD3<Double>) -> [Double] {
        let (a, b) = (lenses[pair.0], lenses[pair.1]), turn = a.rotation.transpose, height = 1 - simd_dot(plane, a.position)
        return matches.map { m in
            let d = turn * Self.ray(a, pixels[m.moment][pair.0][m.a]), q = Self.ray(b, pixels[m.moment][pair.1][m.b]), toward = simd_dot(plane, d)
            guard height * toward > 1e-9 else { return 1e4 }
            let there = b.rotation * (a.position + d * (height / toward) - b.position)
            guard there.z > 1e-6 else { return 1e4 }
            return simd_length((SIMD2(there.x, there.y) / there.z - SIMD2(q.x, q.y)) * b.focal)
        }
    }

    private func onFloor(_ lenses: [Lens], _ matches: [[Match]], _ plane: SIMD3<Double>, within: Double) -> [[Bool]] {
        zip(pairs, matches).map { pair, list in zip(list, overFloor(lenses, pair, list, plane)).map { $0.moment == 0 && $1 < within } }
    }

    /// Keeps matches on the floor, and those that a third camera sees where they should be. Its view of them then counts as well.
    private func confirm(_ lenses: [Lens], _ matches: [[Match]], plane: SIMD3<Double>?, within: Double) throws -> [[Match]] {
        let size = Features.descriptorSize
        let places = try concurrentMap(features.count) { t in lenses.indices.map { i in pixels[t][i].map { let r = Self.ray(lenses[i], $0); return SIMD2(r.x, r.y) * lenses[i].focal } } }
        let flat = plane.map { onFloor(lenses, matches, $0, within: max(within, 5)) }
        var result = pairs.map { _ in Set<Match>() }
        let number = Dictionary(uniqueKeysWithValues: pairs.enumerated().map { (SIMD2($1.0, $1.1), $0) })
        for (k, pair) in pairs.enumerated() {
            let list = matches[k]
            let thirds = try concurrentMap(list.count) { n -> [(camera: Int, feature: Int)]? in
                let m = list[n], (a, b) = (lenses[pair.0], lenses[pair.1])
                let point = Self.meet(a, b, Self.ray(a, pixels[m.moment][pair.0][m.a]), Self.ray(b, pixels[m.moment][pair.1][m.b]))
                var seen: [(Int, Int)] = []
                for c in lenses.indices where c != pair.0 && c != pair.1 {
                    let p = lenses[c].rotation * (point - lenses[c].position)
                    guard p.z > 1e-6 else { continue }
                    let at = SIMD2(p.x, p.y) / p.z * lenses[c].focal, there = places[m.moment][c], other = features[m.moment][c].descriptors
                    var best = (-1, Self.thirdSimilarity)
                    for (f, place) in there.enumerated() where simd_distance_squared(place, at) < within * within {
                        let value = other.withUnsafeBufferPointer { q in
                            max(features[m.moment][pair.0].descriptors.withUnsafeBufferPointer { Self.similarity($0.baseAddress! + m.a * size, q.baseAddress! + f * size) },
                                features[m.moment][pair.1].descriptors.withUnsafeBufferPointer { Self.similarity($0.baseAddress! + m.b * size, q.baseAddress! + f * size) })
                        }
                        if value > best.1 { best = (f, value) }
                    }
                    if best.0 >= 0 { seen.append((c, best.0)) }
                }
                return !seen.isEmpty || flat?[k][n] == true ? seen : nil
            }
            for (m, seen) in zip(list, thirds) {
                guard let seen else { continue }
                result[k].insert(m)
                for (c, f) in seen { for (camera, own) in [(pair.0, m.a), (pair.1, m.b)] {
                    if let n = number[camera < c ? SIMD2(camera, c) : SIMD2(c, camera)] {
                        result[n].insert(camera < c ? Match(moment: m.moment, a: own, b: f) : Match(moment: m.moment, a: f, b: own))
                    }
                } }
            }
        }
        // Sets have no order, but results should not change from run to run.
        return result.map { $0.sorted { ($0.moment, $0.a, $0.b) < ($1.moment, $1.a, $1.b) } }
    }

    /// Whether two rays meet in front of both cameras, and not much farther away than the cameras are from each other.
    private static func isInFront(_ a: Lens, _ b: Lens, _ p: SIMD3<Double>, _ q: SIMD3<Double>) -> Bool {
        let u = a.rotation.transpose * p, v = b.rotation.transpose * q, w = b.position - a.position
        let uu = simd_dot(u, u), uv = simd_dot(u, v), vv = simd_dot(v, v), uw = simd_dot(u, w), vw = simd_dot(v, w), d = uu * vv - uv * uv
        let s = (vv * uw - uv * vw) / d, t = (uv * uw - uu * vw) / d
        return s > 0.05 && t > 0.05 && s < 20 && t < 20
    }

    /// Cosine of the angle between two descriptors, which are 512 times unit vectors.
    private static func similarity(_ a: UnsafePointer<UInt8>, _ b: UnsafePointer<UInt8>) -> Float {
        var sum = SIMD16<UInt32>.zero
        for k in stride(from: 0, to: 128, by: 16) {
            let x = UnsafeRawPointer(a + k).loadUnaligned(as: SIMD16<UInt8>.self), y = UnsafeRawPointer(b + k).loadUnaligned(as: SIMD16<UInt8>.self)
            sum &+= SIMD16<UInt32>(truncatingIfNeeded: SIMD16<UInt16>(truncatingIfNeeded: x) &* SIMD16<UInt16>(truncatingIfNeeded: y))
        }
        return Float(sum.wrappedSum()) / 262144
    }
}
