import Accelerate
import Foundation
import GossamerTracking
import Metal
import simd

/// Makes approximate cameras exact where there are only a few, far apart, that all look at the same place.
///
/// Things look different from 50 degrees to the side, and few details can be told from all others. But the approximate cameras say on
/// which line of the other photo each must be. Comparing only what lies near that line finds many more, and better cameras narrow it down.
///
/// Most of what matches lies on the floor, and a single plane says little about lenses. So its flatness is used as well, and whoever moves
/// about above it is matched at several moments. Off the floor a third camera must agree, for about half of those matches are wrong.
struct FixedCameraRefiner: @unchecked Sendable { // Its Metal objects never change.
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

    /// A photo's features in upright strips, each from top to bottom: x, y and which one
    private struct Strips {
        var low, width: Float, first: [UInt32], features: [SIMD4<Float>]

        /// Calls `body` with all that may be within `reach` of a place, and a few more.
        func near(_ at: SIMD2<Double>, _ reach: Double, _ body: (Int) -> Void) {
            let at = SIMD2<Float>(at), reach = Float(reach) + 0.01, last = first.count - 2
            guard at.x + reach >= low, at.x - reach <= low + width * Float(last + 1) else { return }
            for strip in max(Int((at.x - reach - low) / width) - 1, 0)...min(max(Int((at.x + reach - low) / width) + 1, 0), last) {
                var (i, high) = (Int(first[strip]), Int(first[strip + 1]))
                let end = high
                while i < high { let middle = (i + high) / 2; if features[middle].y < at.y - reach { i = middle + 1 } else { high = middle } }
                while i < end, features[i].y <= at.y + reach { body(Int(features[i].z.bitPattern)); i += 1 }
            }
        }
    }

    /// Where cameras see features, per moment that was looked at and camera
    private struct Seen {
        var rows: [Int: Int], cameras: Int, rays: [[SIMD3<Double>]], strips: [Strips]
        func place(_ moment: Int, _ camera: Int) -> Int { rows[moment]! * cameras + camera }
    }

    /// Match `Search` and `Match` in Matching.metal.
    private struct Search { var a, b, count, index: UInt32; var low, width: SIMD2<Float>; var band, similarity: Float }
    private static let strips = 64
    private struct Found { var index: UInt32; var best, second: Float }
    private let gpu: GPU, alongLines: MTLComputePipelineState, descriptors: MTLBuffer
    /// Where the features of each moment and camera start among all, and then how many there are
    private let offsets: [[Int]]

    /// Every one of the `guesses` has all cameras, in pixels of the photos in which the features were found. Features are listed per moment
    /// and camera.
    init(_ guesses: [[Camera]], features: [[Features]], gpu: GPU) throws {
        (candidates, self.features, self.gpu) = (guesses, features, gpu)
        alongLines = try gpu.pipeline("alongLines", in: "Matching")
        var total = 0
        offsets = features.map { $0.map { one in defer { total += one.count }; return total } } + [[total]]
        guard let buffer = gpu.device.makeBuffer(length: max(total, 1) * Features.descriptorSize, options: .storageModeShared) else { throw GossamerError.gpu("not enough memory for the features") }
        for (own, starts) in zip(features, offsets) { for (one, start) in zip(own, starts) {
            one.descriptors.withUnsafeBytes { if $0.count > 0 { (buffer.contents() + start * Features.descriptorSize).copyMemory(from: $0.baseAddress!, byteCount: $0.count) } }
        } }
        descriptors = buffer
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
            try Interruption.check()
        }
        log.append("guesses tried: " + tried.map { "\($0.guess): \($0.count)" }.joined(separator: ", ") + " matches off the floor")
        var best: (result: Result, count: Int)?
        for (k, (i, _)) in tried.sorted(by: { ($0.count, $1.guess) > ($1.count, $0.guess) }).prefix(3).enumerated() {
            try progress(0.5 + 0.5 * Double(k) / 3)
            begin(candidates[i])
            let found = try? refine(quick: false)
            try Interruption.check()
            guard let now = found else { continue }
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
                let (found, seen) = try match(now, moments: moments, band: band)
                matches = try confirm(now, found, seen, plane: plane, within: max(band / 2, 3))
            } else {
                matches = try match(now, moments: [0], band: band).matches
            }
            guard matches.map(\.count).reduce(0, +) >= 50 else { throw GossamerError.scene("Gossamer couldn't work out where these cameras stood. Each needs to show much of what the others do") }
            // The focal length stays about where it started until there is more than the floor.
            var from = x
            if let plane { from += [plane.x, plane.y, plane.z] }
            let solved = try solve(from, matches, scale: scale, flat: plane != nil, focalDoubt: isLate ? Self.commonDoubts[0] : 0.005)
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

    /// `ray` of many, eight at a time. Gives the same numbers.
    private static func rays(_ lens: Lens, _ pixels: [SIMD2<Double>]) -> [SIMD3<Double>] {
        typealias Eight = SIMD8<Double>
        return [SIMD3<Double>](unsafeUninitializedCapacity: pixels.count) { result, count in
            count = pixels.count
            for from in stride(from: 0, to: pixels.count, by: 8) {
                let some = from..<min(from + 8, pixels.count)
                var x = Eight(repeating: 0), y = x
                for i in some { (x[i - from], y[i - from]) = (pixels[i].x, pixels[i].y) }
                x = (x - lens.center.x) / lens.focal.x
                y = (y - lens.center.y) / lens.focal.y
                let target: Eight = (x * x + y * y).squareRoot(), k1 = Eight(repeating: lens.bend.x), k2 = Eight(repeating: lens.bend.y), one = Eight(repeating: 1)
                var r = target
                for _ in 0..<5 {
                    let r2: Eight = r * r
                    let bent: Eight = one + r2 * (k1 + r2 * k2)
                    let inner: Eight = 3 * k1 + r2 * 5 * k2
                    let slope: Eight = one + r2 * inner
                    let off: Eight = r * bent - target
                    r -= off / slope.replacing(with: 0.1, where: slope .< 0.1)
                }
                let scale = (r / target).replacing(with: 0, where: target .<= 1e-12)
                (x, y) = (x * scale, y * scale)
                for i in some { (result.baseAddress! + i).initialize(to: SIMD3(x[i - from], y[i - from], 1)) }
            }
        }
    }

    /// Takes a ray of `a` to the line in `b` where the same thing must be.
    private static func essential(_ a: Lens, _ b: Lens) -> simd_double3x3 {
        let r = b.rotation * a.rotation.transpose, t = b.rotation * (a.position - b.position)
        return simd_double3x3(columns: (simd_cross(t, r[0]), simd_cross(t, r[1]), simd_cross(t, r[2])))
    }

    /// The rays of both cameras to their matches
    private struct Sight { var a, b: [SIMD3<Double>] }

    /// Takes over what `known` lenses saw where that is the same, for most changes only move or turn a camera.
    private func sight(_ lenses: [Lens], _ pair: (Int, Int), _ matches: [Match], known: (lenses: [Lens], sight: Sight)? = nil) -> Sight {
        func isSame(_ i: Int) -> Bool { known.map { $0.lenses[i].focal == lenses[i].focal && $0.lenses[i].center == lenses[i].center && $0.lenses[i].bend == lenses[i].bend } ?? false }
        return Sight(a: isSame(pair.0) ? known!.sight.a : Self.rays(lenses[pair.0], matches.map { pixels[$0.moment][pair.0][$0.a] }),
                     b: isSame(pair.1) ? known!.sight.b : Self.rays(lenses[pair.1], matches.map { pixels[$0.moment][pair.1][$0.b] }))
    }

    /// Distance in pixels between a match and the nearest one that these cameras allow (Sampson's approximation).
    private func errors(_ lenses: [Lens], _ pair: (Int, Int), _ matches: [Match], _ sight: Sight? = nil) -> [Double] {
        let sight = sight ?? self.sight(lenses, pair, matches), (a, b) = (lenses[pair.0], lenses[pair.1]), e = Self.essential(a, b), back = e.transpose
        return matches.indices.map { i in
            let p = sight.a[i], q = sight.b[i], l = e * p, k = back * q
            let u = SIMD2(l.x, l.y) / b.focal, v = SIMD2(k.x, k.y) / a.focal
            return simd_dot(q, l) / max(simd_length_squared(u) + simd_length_squared(v), 1e-30).squareRoot()
        }
    }

    /// Levenberg-Marquardt with a Cauchy loss. If `flat`, the last three values of `from` are the floor.
    private func solve(_ from: [Double], _ matches: [[Match]], scale: Double, flat: Bool, focalDoubt: Double) throws -> [Double] {
        let n = from.count, count = start.count, shared = count * Self.own
        var doubts = (0..<n).map { $0 < shared ? Self.doubts[$0 % Self.own] : $0 < shared + Self.common ? Self.commonDoubts[$0 - shared] : 1e3 }
        doubts[shared] = focalDoubt
        let stillAt = matches.map { list in list.indices.filter { list[$0].moment == 0 } }, still = zip(matches, stillAt).map { list, at in at.map { list[$0] } }
        /// Of one pair of cameras. The rest of them don't matter to it.
        @Sendable func residuals(_ x: [Double], _ k: Int, known: (lenses: [Lens], sight: Sight)? = nil) -> [Double] {
            let lenses = lenses(x), seen = sight(lenses, pairs[k], matches[k], known: known)
            var all = errors(lenses, pairs[k], matches[k], seen).map { $0 / scale }
            if flat {
                let own = Sight(a: stillAt[k].map { seen.a[$0] }, b: stillAt[k].map { seen.b[$0] })
                all += overFloor(lenses, pairs[k], still[k], SIMD3(x[n - 3], x[n - 2], x[n - 1]), own).map { $0 / Self.flatness }
            }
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
            try Interruption.check()
            let now = (x, r), h = 1e-6
            // Each pair depends on its two cameras, and on what all share.
            let parts = try! concurrentMap(pairs.count) { k -> (used: [Int], a: [Double], b: [Double]) in
                let used = [pairs[k].0, pairs[k].1].flatMap { Array($0 * Self.own..<($0 + 1) * Self.own) } + Array(shared..<n), m = used.count, r = now.1[k]
                guard !r.isEmpty else { return (used, [], []) }
                let weights = r.map { 1 / (1 + $0 * $0) }, lenses = lenses(now.0), known = (lenses, sight(lenses, pairs[k], matches[k]))
                let slopes = used.map { j -> [Double] in
                    var nudged = now.0
                    nudged[j] += h
                    return vDSP.divide(vDSP.subtract(residuals(nudged, k, known: known), r), h)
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

    /// Details that are each other's most similar one among those near their line, per pair of cameras.
    private func match(_ lenses: [Lens], moments: [Int], band: Double) throws -> (matches: [[Match]], seen: Seen) {
        let cameras = start.count, jobs = moments.flatMap { t in pairs.map { (moment: t, a: $0.0, b: $0.1) } }.filter { !pixels[$0.moment][$0.a].isEmpty && !pixels[$0.moment][$0.b].isEmpty }
        guard !jobs.isEmpty else { return (pairs.map { _ in [] }, Seen(rows: [:], cameras: cameras, rays: [], strips: [])) }
        let seen = try concurrentMap(moments.count * cameras) { n in Self.rays(lenses[n % cameras], pixels[moments[n / cameras]][n % cameras]) }
        let row = Dictionary(uniqueKeysWithValues: moments.enumerated().map { ($1, $0) })
        @Sendable func rays(_ moment: Int, _ camera: Int) -> [SIMD3<Double>] { seen[row[moment]! * cameras + camera] }

        // The GPU compares each detail with all that lie near its line.
        var total = 0
        let places = jobs.map { job in defer { total += pixels[job.moment][job.a].count }; return total }
        let all = offsets.last!.last!, strips = Self.strips
        let there = try gpu.buffer("lines.there", length: all * 2 * 16), starts = try gpu.buffer("lines.starts", length: moments.count * cameras * 2 * (strips + 1) * 4)
        let lines = try gpu.buffer("lines.lines", length: total * 16), output = try gpu.buffer("lines.found", length: total * MemoryLayout<Found>.stride)
        nonisolated(unsafe) let placed = there.contents().assumingMemoryBound(to: SIMD4<Float>.self), firsts = starts.contents().assumingMemoryBound(to: UInt32.self)
        nonisolated(unsafe) let drawn = lines.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        // Every photo is cut into upright strips with its details from top to bottom, and into level ones with them from left to right. So what
        // is near a line lies together in each strip.
        let areas = try concurrentMap(moments.count * cameras) { n -> (low: SIMD2<Float>, width: SIMD2<Float>) in
            let t = moments[n / cameras], c = n % cameras
            // In pixels without distortion
            let places = seen[n].map { SIMD2<Float>(SIMD2($0.x, $0.y) * lenses[c].focal) }
            guard let one = places.first else { return (.zero, .one) }
            let low = places.reduce(one, simd_min), width = simd_max((places.reduce(one, simd_max) - low) / Float(strips) * 1.0001, SIMD2(repeating: 1e-3))
            for way in 0..<2 {
                let strip = places.map { min(Int(($0[way] - low[way]) / width[way]), strips - 1) }
                let order = places.indices.sorted { (strip[$0], places[$0][1 - way], $0) < (strip[$1], places[$1][1 - way], $1) }
                let to = placed + (way * all + offsets[t][c]), first = firsts + (n * 2 + way) * (strips + 1)
                var next = 0
                for (i, k) in order.enumerated() {
                    while next <= strip[k] { first[next] = UInt32(i); next += 1 }
                    to[i] = SIMD4(places[k].x, places[k].y, Float(bitPattern: UInt32(k)), 0)
                }
                while next <= strips { first[next] = UInt32(order.count); next += 1 }
            }
            return (low, width)
        }
        _ = try concurrentMap(jobs.count) { n in
            let job = jobs[n], b = lenses[job.b], e = Self.essential(lenses[job.a], b)
            for (k, r) in rays(job.moment, job.a).enumerated() {
                let l = e * r, side = SIMD2(l.x, l.y) / b.focal, length = simd_length(side)
                drawn[places[n] + k] = SIMD4<Float>(SIMD4(side.x / length, side.y / length, l.z / length, 0))
            }
        }
        try gpu.run("match along lines") { commands in
            try commands.compute { encoder in
                encoder.set(alongLines, [0: descriptors, 1: there, 2: lines, 3: output, 5: starts])
                encoder.setValue(all, index: 6)
                for (job, place) in zip(jobs, places) {
                    var search = Search(a: UInt32(offsets[job.moment][job.a]), b: UInt32(offsets[job.moment][job.b]), count: UInt32(pixels[job.moment][job.b].count),
                                        index: UInt32(row[job.moment]! * cameras + job.b), low: areas[row[job.moment]! * cameras + job.b].low,
                                        width: areas[row[job.moment]! * cameras + job.b].width, band: Float(band), similarity: Self.similarity)
                    encoder.setBytes(&search, length: MemoryLayout<Search>.stride, index: 4)
                    encoder.setBufferOffset(place * 16, index: 2)
                    encoder.setBufferOffset(place * MemoryLayout<Found>.stride, index: 3)
                    encoder.dispatch(threads: pixels[job.moment][job.a].count)
                }
            }
        }

        nonisolated(unsafe) let records = output.contents().assumingMemoryBound(to: Found.self)
        let lists = try concurrentMap(jobs.count) { n -> [Match] in
            let job = jobs[n], own = rays(job.moment, job.a), other = rays(job.moment, job.b), at = pixels[job.moment]
            let forward = UnsafeBufferPointer(start: records + places[n], count: own.count)
            var back = [(a: Int, best: Float)](repeating: (-1, -1), count: other.count)
            for (k, f) in forward.enumerated() where f.best > back[Int(f.index)].best { back[Int(f.index)] = (k, f.best) }
            var used = Set<SIMD4<Int32>>()
            return forward.indices.compactMap { k -> Match? in
                let f = forward[k], b = Int(f.index)
                guard f.best > Self.similarity, back[b].a == k, (2 - 2 * f.best).squareRoot() < Self.ratio * (2 - 2 * f.second).squareRoot(),
                      Self.isInFront(lenses[job.a], lenses[job.b], own[k], other[b]) else { return nil }
                let place = SIMD4<Int32>(SIMD4(lowHalf: at[job.a][k], highHalf: at[job.b][b]) / 3)
                return used.insert(place).inserted ? Match(moment: job.moment, a: k, b: b) : nil
            }
        }
        // The strips on their own, as the next search writes over these.
        let kept = areas.enumerated().map { n, area in
            let from = offsets[moments[n / cameras]][n % cameras]
            return Strips(low: area.low.x, width: area.width.x, first: Array(UnsafeBufferPointer(start: firsts + n * 2 * (Self.strips + 1), count: Self.strips + 1)),
                          features: Array(UnsafeBufferPointer(start: placed + from, count: seen[n].count)))
        }
        return (pairs.map { pair in zip(jobs, lists).flatMap { ($0.a, $0.b) == pair ? $1 : [] } }, Seen(rows: row, cameras: cameras, rays: seen, strips: kept))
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
    private func overFloor(_ lenses: [Lens], _ pair: (Int, Int), _ matches: [Match], _ plane: SIMD3<Double>, _ sight: Sight? = nil) -> [Double] {
        let sight = sight ?? self.sight(lenses, pair, matches), (a, b) = (lenses[pair.0], lenses[pair.1]), turn = a.rotation.transpose, height = 1 - simd_dot(plane, a.position)
        return matches.indices.map { i in
            let d = turn * sight.a[i], q = sight.b[i], toward = simd_dot(plane, d)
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
    private func confirm(_ lenses: [Lens], _ matches: [[Match]], _ seen: Seen, plane: SIMD3<Double>?, within: Double) throws -> [[Match]] {
        let size = Features.descriptorSize
        let known = seen
        let flat = plane.map { onFloor(lenses, matches, $0, within: max(within, 5)) }
        var result = pairs.map { _ in Set<Match>() }
        let number = Dictionary(uniqueKeysWithValues: pairs.enumerated().map { (SIMD2($1.0, $1.1), $0) })
        for (k, pair) in pairs.enumerated() {
            let list = matches[k]
            let thirds = try concurrentMap(list.count) { n -> [(camera: Int, feature: Int)]? in
                let m = list[n], (a, b) = (lenses[pair.0], lenses[pair.1])
                let point = Self.meet(a, b, known.rays[known.place(m.moment, pair.0)][m.a], known.rays[known.place(m.moment, pair.1)][m.b])
                var seen: [(Int, Int)] = []
                for c in lenses.indices where c != pair.0 && c != pair.1 {
                    let p = lenses[c].rotation * (point - lenses[c].position)
                    guard p.z > 1e-6 else { continue }
                    let at = SIMD2(p.x, p.y) / p.z * lenses[c].focal, there = known.place(m.moment, c), rays = known.rays[there], other = features[m.moment][c].descriptors
                    var best = (-1, Self.thirdSimilarity)
                    known.strips[there].near(at, within) { f in
                        guard simd_distance_squared(SIMD2(rays[f].x, rays[f].y) * lenses[c].focal, at) < within * within else { return }
                        let value = other.withUnsafeBufferPointer { q in
                            max(features[m.moment][pair.0].descriptors.withUnsafeBufferPointer { Self.similarity($0.baseAddress! + m.a * size, q.baseAddress! + f * size) },
                                features[m.moment][pair.1].descriptors.withUnsafeBufferPointer { Self.similarity($0.baseAddress! + m.b * size, q.baseAddress! + f * size) })
                        }
                        if value > best.1 || value == best.1 && f < best.0 { best = (f, value) }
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
