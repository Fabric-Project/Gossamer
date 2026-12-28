import Foundation
import GossamerTracking
import simd

extension FixedCameraRefiner
{
    /// Keeps matches on the floor, and those that a third camera sees where they should be. Its view of them then counts as well.
    struct ThirdCameraCheck
    {
        private static let leastSimilarity: Float = 0.6

        let features: [[Features]], lenses: [Lens], pairs: [(Int, Int)], seen: Seen
        /// How far in pixels from where it should be
        let within: Double

        /// `onFloor` tells which matches are, if there is a floor.
        func confirm(_ matches: [[Match]], onFloor: [[Bool]]?) throws -> [[Match]]
        {
            var result = pairs.map { _ in Set<Match>() }
            for (k, pair) in pairs.enumerated()
            {
                let list = matches[k]
                let thirds = try concurrentMap(list.count) { third(pair, list[$0]) }
                for (n, match) in list.enumerated() where !thirds[n].isEmpty || onFloor?[k][n] == true
                {
                    result[k].insert(match)
                    for third in thirds[n]
                    {
                        add(third, pair, match, &result)
                    }
                }
            }
            // Sets have no order, but results should not change from run to run.
            return result.map { $0.sorted { ($0.moment, $0.a, $0.b) < ($1.moment, $1.a, $1.b) } }
        }

        /// The match of a third camera with both others
        private func add(_ third: (camera: Int, feature: Int), _ pair: (Int, Int), _ match: Match, _ result: inout [Set<Match>])
        {
            let (c, f) = third
            for (camera, own) in [(pair.0, match.a), (pair.1, match.b)]
            {
                let wanted = camera < c ? (camera, c) : (c, camera)
                if let n = pairs.firstIndex(where: { $0 == wanted })
                {
                    let (a, b) = camera < c ? (own, f) : (f, own)
                    result[n].insert(Match(moment: match.moment, a: a, b: b))
                }
            }
        }

        /// Other cameras that see the same, and which of their features it is
        private func third(_ pair: (Int, Int), _ match: Match) -> [(camera: Int, feature: Int)]
        {
            let p = seen.rays[seen.place(match.moment, pair.0)][match.a]
            let q = seen.rays[seen.place(match.moment, pair.1)][match.b]
            let point = lenses[pair.0].meet(lenses[pair.1], p, q)
            return lenses.indices.filter { $0 != pair.0 && $0 != pair.1 }.compactMap { c in
                let there = lenses[c].rotation * (point - lenses[c].position)
                guard there.z > 1e-6 else
                {
                    return nil
                }
                let at = SIMD2(there.x, there.y) / there.z * lenses[c].focal
                return mostSimilar(c, at, pair, match).map { (c, $0) }
            }
        }

        private func mostSimilar(_ camera: Int, _ at: SIMD2<Double>, _ pair: (Int, Int), _ match: Match) -> Int?
        {
            let place = seen.place(match.moment, camera)
            let rays = seen.rays[place]
            let focal = lenses[camera].focal
            let own = features[match.moment]
            var best = (feature: -1, value: Self.leastSimilarity)
            seen.strips[place].near(at, within) { f in
                guard simd_distance_squared(SIMD2(rays[f].x, rays[f].y) * focal, at) < within * within else
                {
                    return
                }
                let value = max(
                    Self.similarity(own[pair.0], match.a, own[camera], f), Self.similarity(own[pair.1], match.b, own[camera], f))
                if value > best.value || value == best.value && f < best.feature
                {
                    best = (f, value)
                }
            }
            return best.feature >= 0 ? best.feature : nil
        }

        /// Cosine of the angle between two descriptors, which are 512 times unit vectors.
        private static func similarity(_ one: Features, _ i: Int, _ other: Features, _ j: Int) -> Float
        {
            one.descriptors.withUnsafeBytes { a in
                other.descriptors.withUnsafeBytes { b in
                    var sum = SIMD16<UInt32>.zero
                    for k in stride(from: 0, to: 128, by: 16)
                    {
                        let x = a.loadUnaligned(fromByteOffset: i * Features.descriptorSize + k, as: SIMD16<UInt8>.self)
                        let y = b.loadUnaligned(fromByteOffset: j * Features.descriptorSize + k, as: SIMD16<UInt8>.self)
                        let product = SIMD16<UInt16>(truncatingIfNeeded: x) &* SIMD16<UInt16>(truncatingIfNeeded: y)
                        sum &+= SIMD16<UInt32>(truncatingIfNeeded: product)
                    }
                    return Float(sum.wrappedSum()) / 262144
                }
            }
        }
    }
}
