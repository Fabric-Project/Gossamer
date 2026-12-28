import CoreMedia
import Foundation
import GossamerTracking
import Metal
import Synchronization
import simd

/// Lines up the ways of several phones, or the stretches of one that lost its way. Each counts from where it began, but all know what is up, and LiDAR tells how
/// long a meter is and where the details in a picture are. So details that two ways both show leave only a turn to the side and a shift to find, and how much
/// they disagree about meters.
struct TakeAlignment {
    /// What takes one way to another: `side` turns around the vertical.
    struct Move: Sendable {
        var scale: Float = 1, side: Float = 0, shift = SIMD3<Float>.zero
        var similarity: Similarity { Similarity(scale: scale, rotation: simd_quatf(angle: side, axis: [0, 0, 1]), translation: shift) }

        /// The one that fits best. Heights must be the same in both.
        init?(_ pairs: some Collection<(from: SIMD3<Float>, to: SIMD3<Float>)>) {
            let n = Float(pairs.count), a = pairs.reduce(SIMD3<Float>.zero) { $0 + $1.from } / n, b = pairs.reduce(SIMD3<Float>.zero) { $0 + $1.to } / n
            var along: Float = 0, across: Float = 0, up: Float = 0, spread: Float = 0
            for (from, to) in pairs {
                let p = from - a, q = to - b
                along += p.x * q.x + p.y * q.y
                across += p.x * q.y - p.y * q.x
                up += p.z * q.z
                spread += simd_length_squared(p)
            }
            guard spread > 1e-6 else { return nil }
            side = atan2(across, along)
            scale = (simd_length(SIMD2(along, across)) + up) / spread
            shift = b - scale * simd_quatf(angle: side, axis: [0, 0, 1]).act(a)
        }
    }

    /// Finds the move that most pairs of the same thing agree on, though most pairs may be wrong. `groups` are pairs from the same two pictures.
    static func fit(_ groups: [[(from: SIMD3<Float>, to: SIMD3<Float>)]], within limit: Float = 0.12) -> (move: Move, agree: Int, groups: Int)? {
        let groups = groups.filter { $0.count >= 8 }.sorted { $0.count > $1.count }.prefix(60), all = groups.flatMap { $0 }
        guard !all.isEmpty else { return nil }
        var random = SeededRandom(state: 5), best: (move: Move, agree: Int)?
        let some = Array(all.shuffled(using: &random).prefix(1500))
        func agree(_ move: Move, _ pairs: [(from: SIMD3<Float>, to: SIMD3<Float>)]) -> [(from: SIMD3<Float>, to: SIMD3<Float>)] {
            let place = move.similarity
            return pairs.filter { simd_distance(place.applied(to: $0.from), $0.to) < limit }
        }
        for k in 0..<4000 {
            let group = groups[k % groups.count], one = group.randomElement(using: &random)!, two = group.randomElement(using: &random)!
            guard simd_distance(one.from, two.from) > 0.3, let move = Move([one, two]), (0.7...1.4).contains(move.scale) else { continue }
            let count = agree(move, some).count
            if count > best?.agree ?? 0 { best = (move, count) }
        }
        guard var move = best?.move else { return nil }
        for _ in 0..<8 { if let better = Move(agree(move, all)) { move = better } }
        let seen = groups.map { agree(move, $0).count }.filter { $0 >= 8 }
        return (move, seen.reduce(0, +), seen.count)
    }

    /// How many details must agree, and how many pairs of pictures must have some of them
    private static let enough = (details: 60, pairs: 3)

    /// Moves for all but the largest way, by `Sensed.Pose.way`, in meters: from it to the largest one. Those that can't be told are missing.
    static func moves(_ photos: [PhotoInfo], _ sensed: [Sensed?], device: MTLDevice) throws -> (main: Int, moves: [Int: Similarity]) {
        let placed = photos.indices.filter { sensed[$0]?.pose != nil }, grouped: [Int: [Int]] = Dictionary(grouping: placed) { sensed[$0]!.pose!.way }
        let ways = grouped.sorted { a, b in a.value.count != b.value.count ? a.value.count > b.value.count : a.key < b.key }
        guard let main = ways.first?.key else { return (0, [:]) }
        // All against all, but not more than takes a few seconds
        let couples = Double(ways.count * max(ways.count - 1, 1)), most = min(16, max(Int((4000 / couples).squareRoot()), 4))
        var chosen: [Int] = [], places: [[SIMD3<Float>?]] = []
        for (_, frames) in ways {
            let able: [Int] = frames.filter { photos[$0].hasDepth && sensed[$0]!.pose!.perMeter > 0 }, count = min(most, able.count)
            for k in 0..<count { chosen.append(able[(2 * k + 1) * able.count / (2 * count)]) }
        }
        guard Set(chosen.map { sensed[$0]!.pose!.way }).count > 1 else { return (main, [:]) }
        var maps: [Int: DepthPicture] = [:]
        for (_, own) in Dictionary(grouping: chosen, by: { photos[$0].url }) {
            for (i, map) in zip(own, try photos[own[0]].capture!.depths(at: own.map { photos[$0].time! })) { maps[i] = map }
        }
        let gpu = try GPU(device: device), finder = try FeatureFinder(gpu: gpu), set = PhotoSet(photos, processor: try ImageProcessor(gpu: gpu))
        var features: [Features] = []
        try set.resized(chosen, longestSide: 1000) { batch in
            let found = try finder.find(batch.map(\.image), limit: 3000)
            for ((i, image), own) in zip(batch, found) {
                features.append(own)
                let pose = sensed[i]!.pose!, camera = pose.camera, map = maps[i], nearest = map.map { nearestToTrust($0.meters) } ?? 0
                let size = SIMD2(Float(image.width), Float(image.height)), back = simd_float3x3(camera.matrix).transpose
                places.append(own.positions.map { at in
                    guard let map, let far = map.meters(at: at / size, from: nearest) else { return nil }
                    let ray = (at / size * SIMD2(Float(camera.width), Float(camera.height)) - camera.center) / camera.focal
                    return camera.position / pose.perMeter + back * (SIMD3(ray, 1) * far)
                })
            }
        }
        let way = chosen.map { sensed[$0]!.pose!.way }, pairs = chosen.indices.flatMap { a in (a + 1..<chosen.count).filter { way[$0] != way[a] }.map { (a, $0) } }
        let matches = try FeatureMatcher(gpu: gpu, features: features).match(pairs)
        var seen: [SIMD2<Int>: [[(from: SIMD3<Float>, to: SIMD3<Float>)]]] = [:]
        for ((a, b), found) in zip(pairs, matches) {
            seen[[way[a], way[b]], default: []].append(found.compactMap { m in places[a][Int(m.a)].flatMap { p in places[b][Int(m.b)].map { (p, $0) } } })
        }
        let found = seen.compactMapValues { fit($0) }.filter { $0.value.agree >= enough.details && $0.value.groups >= enough.pairs }
        // The surest first, each onto one that is in place already
        var moves = [main: Similarity.identity]
        while let next = found.filter({ (moves[$0.key.x] == nil) != (moves[$0.key.y] == nil) }).max(by: { $0.value.agree < $1.value.agree }) {
            let move = next.value.move.similarity
            if let known = moves[next.key.y] { moves[next.key.x] = known.after(move) } else { moves[next.key.y] = moves[next.key.x]!.after(move.inverse) }
        }
        moves[main] = nil
        return (main, moves)
    }

    /// The last ones, as the preview needs them, and then the solver
    private static let known = Mutex<(photos: [String], result: (main: Int, moves: [Int: Similarity]))?>(nil)

    /// The same with all poses in one place, as far as that can be found out.
    static func joined(_ sensed: [Sensed?], _ photos: [PhotoInfo]) -> [Sensed?] {
        guard Set(sensed.compactMap { $0?.pose?.way }).count > 1, let device = MTLCreateSystemDefaultDevice() else { return sensed }
        let ids = photos.map(\.id), result: (main: Int, moves: [Int: Similarity])
        if let last = known.withLock({ $0 }), last.photos == ids { result = last.result } else {
            guard let new = try? moves(photos, sensed, device: device) else { return sensed }
            known.withLock { $0 = (ids, new) }
            result = new
        }
        let unit = sensed.lazy.compactMap { $0?.pose }.first { $0.way == result.main }?.perMeter ?? 0
        return sensed.map { own in
            guard var own, var pose = own.pose, let move = result.moves[pose.way], pose.perMeter > 0, unit > 0 else { return own }
            // From its units to meters, there, and to the units of the largest one
            let place = Similarity(scale: unit, rotation: .init(ix: 0, iy: 0, iz: 0, r: 1), translation: .zero).after(move).after(Similarity(scale: 1 / pose.perMeter, rotation: .init(ix: 0, iy: 0, iz: 0, r: 1), translation: .zero))
            pose.camera = place.applied(to: pose.camera)
            (pose.distance, pose.perMeter, pose.way) = (pose.distance * place.scale, pose.perMeter * place.scale, result.main)
            own.pose = pose
            return own
        }
    }
}

extension Similarity {
    static let identity = Similarity(scale: 1, rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), translation: .zero)
    /// First `other`, then this
    func after(_ other: Similarity) -> Similarity { Similarity(scale: scale * other.scale, rotation: rotation * other.rotation, translation: applied(to: other.translation)) }
    var inverse: Similarity { Similarity(scale: 1 / scale, rotation: rotation.inverse, translation: -rotation.inverse.act(translation) / scale) }
}

extension DepthPicture {
    /// How far away what is at `place` is, a share of the picture's size, but not at edges, where near and far mix. Nil if LiDAR can't tell.
    func meters(at place: SIMD2<Float>, from nearest: Float) -> Float? {
        let x = min(max(Int(place.x * Float(width)), 1), width - 2), y = min(max(Int(place.y * Float(height)), 1), height - 2), i = y * width + x, z = meters[i]
        guard z > nearest, z < 4, abs(meters[i + 1] - meters[i - 1]) < 0.05 * z, abs(meters[i + width] - meters[i - width]) < 0.05 * z else { return nil }
        return z
    }
}
