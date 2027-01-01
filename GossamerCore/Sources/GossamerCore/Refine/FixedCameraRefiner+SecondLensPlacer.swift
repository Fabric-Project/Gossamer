import Foundation
import GossamerTracking
import simd

extension FixedCameraRefiner
{
    /// Finds where the second lenses of phones are. The phone says how they sit next to its first lens, whose place is known by then, along with that of
    /// many details. So they only have to be looked for close to where they should be, and a small correction is all there is to solve for.
    struct SecondLensPlacer
    {
        /// How far in pixels a detail may be from where it should be, and the error from which it is doubted
        private static let rounds: [(reach: Double, scale: Double)] = [(40, 8), (20, 4), (10, 2), (6, 1), (4, 0.5), (4, 0.5)]
        /// With fewer matches, a lens is left out.
        private static let fewest = 200

        private let found: Result, features: [[Features]]
        private let points: [KnownPoint]

        /// `features` are those that `found` was found with, per moment and camera.
        init(_ found: Result, features: [[Features]])
        {
            self.found = found
            self.features = features
            let lenses = zip(found.cameras, found.distortions).map { Lens($0, $1) }
            points = zip(found.pairs, found.matches).flatMap { pair, matches in
                matches.map { match in
                    let own = features[match.moment]
                    let (a, b) = (lenses[pair.0], lenses[pair.1])
                    let position = a.meet(
                        b, a.ray(SIMD2(own[pair.0].positions[match.a])), b.ray(SIMD2(own[pair.1].positions[match.b])))
                    return KnownPoint(moment: match.moment, position: position, views: [(pair.0, match.a), (pair.1, match.b)])
                }
            }
        }

        /// The camera of a second lens, and what it shows of the known points. Nil if that is too little.
        func place(_ second: SecondLens) throws -> (camera: Camera, distortion: Distortion, seen: [(point: KnownPoint, feature: Int)], log: String)?
        {
            let grids = second.features.map { FeatureGrid($0.positions, width: second.camera.width, height: second.camera.height) }
            let start = Lens(found.cameras[second.first], Distortion())
            var guess = SecondLensGuess(first: start, offset: second.offset, camera: second.camera)
            var seen: [(point: KnownPoint, feature: Int)] = []
            for (reach, scale) in Self.rounds
            {
                seen = try match(second, guess.lens, grids, reach)
                guard seen.count >= Self.fewest else
                {
                    return nil
                }
                let places = seen.map { ($0.point.position, SIMD2<Double>(second.features[$0.point.moment].positions[$0.feature])) }
                guess.improve(places, scale: scale)
            }
            let lens = guess.lens
            return (
                lens.camera(like: second.camera), Distortion(k1: Float(lens.bend.x), k2: Float(lens.bend.y)), seen,
                "\(seen.count) matches, \(guess.description)")
        }

        /// The feature most like each known point near where it should be, if it stands out. Each feature is only used once.
        private func match(_ second: SecondLens, _ lens: Lens, _ grids: [FeatureGrid], _ reach: Double) throws
            -> [(point: KnownPoint, feature: Int)]
        {
            let found = try concurrentMap(points.count) { n -> (feature: Int, similarity: Float)? in
                let point = points[n]
                guard let at = lens.project(point.position) else
                {
                    return nil
                }
                return mostSimilar(point, second.features[point.moment], grids[point.moment], at, reach)
            }
            var best: [SIMD2<Int>: (point: Int, similarity: Float)] = [:]
            for (n, one) in found.enumerated()
            {
                guard let one else
                {
                    continue
                }
                let key = SIMD2(points[n].moment, one.feature)
                if one.similarity > best[key]?.similarity ?? 0
                {
                    best[key] = (n, one.similarity)
                }
            }
            return best.sorted { $0.value.point < $1.value.point }.map { (points[$0.value.point], $0.key.y) }
        }

        private func mostSimilar(_ point: KnownPoint, _ others: Features, _ grid: FeatureGrid, _ at: SIMD2<Double>, _ reach: Double) -> (
            feature: Int, similarity: Float
        )?
        {
            var best: (feature: Int, similarity: Float) = (-1, LineMatcher.similarity)
            var next: Float = -1
            grid.near(SIMD2<Float>(at), Float(reach)) { feature in
                let similarity = point.views.map {
                    ThirdCameraCheck.similarity(features[point.moment][$0.camera], $0.feature, others, feature)
                }.max()!
                if similarity > best.similarity
                {
                    // The same detail may have been found twice.
                    if best.feature < 0 || simd_distance(others.positions[feature], others.positions[best.feature]) > 3
                    {
                        next = max(next, best.feature < 0 ? -1 : best.similarity)
                    }
                    best = (feature, similarity)
                }
                else if best.feature < 0 || simd_distance(others.positions[feature], others.positions[best.feature]) > 3
                {
                    next = max(next, similarity)
                }
            }
            let isClear = (2 - 2 * best.similarity).squareRoot() < LineMatcher.ratio * (2 - 2 * next).squareRoot()
            return best.feature >= 0 && isClear ? best : nil
        }
    }
}
