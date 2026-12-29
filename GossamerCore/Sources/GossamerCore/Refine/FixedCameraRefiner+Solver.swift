import Accelerate
import Foundation
import GossamerTracking
import simd

extension FixedCameraRefiner
{
    /// Levenberg-Marquardt with a Cauchy loss
    struct Solver
    {
        /// How far each is expected to be off. Cameras for one scene are mostly alike, but not exactly.
        private static let doubts: [Double] = [0.05, 0.05, 0.05, 0.2, 0.2, 0.2, 0.005, 0.002, 0.003, 0.003]
        static let commonDoubts: [Double] = [0.05, 0.05, 0.05]
        /// How far in pixels the floor is from flat
        private static let flatness = 2.0

        private let guess: Guess, views: Views, matches: [[Match]], scale: Double, isFlat: Bool
        /// Matches of the empty room, and which ones they are among all
        private let still: [[Match]], stillAt: [[Int]]
        private let count: Int, doubts: [Double]
        /// The camera that is farthest away
        private let far: Int

        /// Errors from `scale` on are doubted. If `isFlat`, the last three numbers are the floor.
        init(_ guess: Guess, _ views: Views, _ matches: [[Match]], scale: Double, isFlat: Bool, focalDoubt: Double)
        {
            self.guess = guess
            self.views = views
            self.matches = matches
            self.scale = scale
            self.isFlat = isFlat
            stillAt = matches.map { list in list.indices.filter { list[$0].moment == 0 } }
            still = zip(matches, stillAt).map { list, at in at.map { list[$0] } }
            let own = (0..<guess.shared).map { Self.doubts[$0 % Guess.own] }
            doubts = own + [focalDoubt] + Self.commonDoubts.dropFirst() + (isFlat ? [1e3, 1e3, 1e3] : [])
            count = doubts.count
            far = guess.start.indices.max { simd_length(guess.start[$0].position) < simd_length(guess.start[$1].position) }!
        }

        func solve(_ from: [Double]) throws -> [Double]
        {
            var now = state(from)
            var damping = 1e-3
            for _ in 0..<60
            {
                try Interruption.check()
                let (matrix, slope) = equations(now)
                guard let next = better(than: now, matrix, slope, &damping) else
                {
                    break
                }
                let change = (now.cost - next.cost) / now.cost
                now = next
                if change < 1e-5
                {
                    break
                }
            }
            return now.x
        }

        private func state(_ x: [Double]) -> (x: [Double], residuals: [[Double]], cost: Double)
        {
            let all = try! concurrentMap(matches.count) { residuals(x, $0) }
            return (x, all, cost(all, x))
        }

        /// Of one pair of cameras. The rest of them don't matter to it.
        private func residuals(_ x: [Double], _ k: Int, known: (lenses: [Lens], sight: Sight)? = nil) -> [Double]
        {
            let lenses = guess.lenses(x)
            let pair = views.pairs[k]
            let seen = views.sight(lenses, pair, matches[k], known: known)
            let all = views.errors(lenses, pair, matches[k], seen).map { $0 / scale }
            guard isFlat else
            {
                return all
            }
            let own = Sight(a: stillAt[k].map { seen.a[$0] }, b: stillAt[k].map { seen.b[$0] })
            let plane = SIMD3(x[count - 3], x[count - 2], x[count - 1])
            return all + views.overFloor(lenses, pair, still[k], plane, own).map { $0 / Self.flatness }
        }

        private func cost(_ residuals: [[Double]], _ x: [Double]) -> Double
        {
            var sum = pow(unitError(x), 2)
            for k in x.indices
            {
                sum += pow(x[k] / doubts[k], 2)
            }
            for list in residuals
            {
                for e in list
                {
                    sum += log1p(e * e)
                }
            }
            return sum
        }

        // MARK: The unit

        private func farPosition(_ x: [Double]) -> SIMD3<Double>
        {
            let p = far * Guess.own + 3
            return guess.start[far].position + SIMD3(x[p], x[p + 1], x[p + 2])
        }

        /// Keeps the unit, for the matches say nothing about it.
        private func unitError(_ x: [Double]) -> Double
        {
            (simd_length(farPosition(x)) - simd_length(guess.start[far].position)) * 1e4
        }

        // MARK: Steps

        /// Each pair depends on its two cameras, and on what all share.
        private func equations(_ now: (x: [Double], residuals: [[Double]], cost: Double)) -> (matrix: [Double], slope: [Double])
        {
            let parts = try! concurrentMap(matches.count) { equations($0, now.x, now.residuals[$0]) }
            var matrix = [Double](repeating: 0, count: count * count)
            var slope = [Double](repeating: 0, count: count)
            for part in parts where !part.b.isEmpty
            {
                for (i, p) in part.used.enumerated()
                {
                    slope[p] += part.b[i]
                    for (j, q) in part.used.enumerated()
                    {
                        matrix[p * count + q] += part.a[i * part.used.count + j]
                    }
                }
            }
            hold(now.x, &matrix, &slope)
            return (matrix, slope)
        }

        private func equations(_ k: Int, _ x: [Double], _ r: [Double]) -> (used: [Int], a: [Double], b: [Double])
        {
            let pair = views.pairs[k]
            let own: [Int] = [pair.0, pair.1].flatMap { Array($0 * Guess.own..<($0 + 1) * Guess.own) }
            let used = own + Array(guess.shared..<count)
            guard !r.isEmpty else
            {
                return (used, [], [])
            }
            let m = used.count
            let weights = r.map { 1 / (1 + $0 * $0) }
            let slopes = slopes(k, used, x, r)
            var a = [Double](repeating: 0, count: m * m)
            var b = [Double](repeating: 0, count: m)
            for i in 0..<m
            {
                let weighted = vDSP.multiply(slopes[i], weights)
                b[i] = vDSP.dot(weighted, r)
                for j in 0...i
                {
                    a[i * m + j] = vDSP.dot(weighted, slopes[j])
                    a[j * m + i] = a[i * m + j]
                }
            }
            return (used, a, b)
        }

        private func slopes(_ k: Int, _ used: [Int], _ x: [Double], _ r: [Double]) -> [[Double]]
        {
            let h = 1e-6
            let lenses = guess.lenses(x)
            let known = (lenses, views.sight(lenses, views.pairs[k], matches[k]))
            return used.map { j in
                var nudged = x
                nudged[j] += h
                return vDSP.divide(vDSP.subtract(residuals(nudged, k, known: known), r), h)
            }
        }

        /// Adds what is expected before any match says something.
        private func hold(_ x: [Double], _ matrix: inout [Double], _ slope: inout [Double])
        {
            let direction = simd_normalize(farPosition(x)) * 1e4
            let off = unitError(x)
            let first = far * Guess.own + 3
            for i in 0..<3
            {
                slope[first + i] += direction[i] * off
                for j in 0..<3
                {
                    matrix[(first + i) * count + first + j] += direction[i] * direction[j]
                }
            }
            for k in 0..<count
            {
                matrix[k * count + k] += 1 / (doubts[k] * doubts[k])
                slope[k] += x[k] / (doubts[k] * doubts[k])
            }
        }

        private func better(
            than now: (x: [Double], residuals: [[Double]], cost: Double), _ matrix: [Double], _ slope: [Double], _ damping: inout Double
        ) -> (x: [Double], residuals: [[Double]], cost: Double)?
        {
            for _ in 0..<8
            {
                var a = matrix
                var b = slope.map { -$0 }
                for k in 0..<count
                {
                    a[k * count + k] *= 1 + damping
                }
                if solveSymmetric(&a, &b, count)
                {
                    let next = state(vDSP.add(now.x, b))
                    if next.cost < now.cost
                    {
                        damping = max(damping / 5, 1e-9)
                        return next
                    }
                }
                damping *= 6
            }
            return nil
        }
    }
}
