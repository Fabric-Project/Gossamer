import Foundation
import GossamerTracking
import simd

extension FixedCameraRefiner
{
    /// Makes the cameras of one guess exact.
    struct Attempt
    {
        /// How far from its line a detail may be in pixels, and the error from which the solver doubts it
        private static let early: [(band: Double, scale: Double)] = [(50, 8), (25, 4), (12, 2)]
        /// With the floor and the other moments
        private static let late: [(band: Double, scale: Double)] = [(16, 2), (12, 1), (8, 1), (6, 0.5), (4, 0.5), (4, 0.5)]

        private let guess: Guess, views: Views, features: [[Features]], matcher: LineMatcher
        /// Only finds out how good the guess is.
        private let isQuick: Bool
        private let moments: [Int]
        private var x: [Double]
        private var matches: [[Match]] = [], plane: SIMD3<Double>?
        private(set) var log: [String] = []

        init(_ cameras: [Camera], focals: [Double?], features: [[Features]], pixels: [[[SIMD2<Double>]]], matcher: LineMatcher, isQuick: Bool)
        {
            guess = Guess(cameras, focals: focals)
            views = Views(pairs: guess.pairs, pixels: pixels)
            self.features = features
            self.matcher = matcher
            self.isQuick = isQuick
            let some = max(features.count / 6, 1)
            moments = features.indices.filter { !isQuick || $0 == 0 || $0 % some == 1 % some }
            x = [Double](repeating: 0, count: guess.shared + Guess.common)
        }

        /// Returns how many matches off the floor agree.
        mutating func run() throws -> Int
        {
            for (k, (band, scale)) in Self.early.enumerated()
            {
                if k == 1
                {
                    plane = views.floor(guess.lenses(x), matches)
                }
                matches = try matcher.match(guess.lenses(x), guess.pairs, moments: [0], band: band).matches
                // The focal length stays about where it started until there is more than the floor.
                try solve(band, scale, focalDoubt: 0.005)
            }
            for (band, scale) in isQuick ? [(16, 2), (8, 1)] : Self.late
            {
                try matchLate(band)
                try solve(band, scale, focalDoubt: Solver.commonDoubts[0])
            }
            return matches.map(\.count).reduce(0, +) - countOnFloor()
        }

        private mutating func matchLate(_ band: Double) throws
        {
            let lenses = guess.lenses(x)
            let (found, seen) = try matcher.match(lenses, guess.pairs, moments: moments, band: band)
            let within = max(band / 2, 3)
            let onFloor = plane.map { views.onFloor(lenses, found, $0, within: max(within, 5)) }
            let check = ThirdCameraCheck(features: features, lenses: lenses, pairs: guess.pairs, seen: seen, within: within)
            matches = try check.confirm(found, onFloor: onFloor)
        }

        private mutating func solve(_ band: Double, _ scale: Double, focalDoubt: Double) throws
        {
            guard matches.map(\.count).reduce(0, +) >= 50 else
            {
                throw GossamerError.scene(
                    "Gossamer couldn't work out where these cameras stood. Each needs to show much of what the others do")
            }
            let solver = Solver(guess, views, matches, scale: scale, isFlat: plane != nil, focalDoubt: focalDoubt)
            let solved = try solver.solve(x + (plane.map { [$0.x, $0.y, $0.z] } ?? []))
            x = Array(solved.prefix(guess.shared + Guess.common))
            if plane != nil
            {
                plane = SIMD3(solved[x.count], solved[x.count + 1], solved[x.count + 2])
            }
            if !isQuick
            {
                note(band)
            }
        }

        private func countOnFloor() -> Int
        {
            plane.map { views.onFloor(guess.lenses(x), matches, $0, within: 6).joined().count { $0 } } ?? 0
        }

        private mutating func note(_ band: Double)
        {
            let lenses = guess.lenses(x)
            let off = zip(guess.pairs, matches).flatMap { views.errors(lenses, $0, $1) }.map(abs).sorted()
            let counts = zip(guess.pairs, matches).map { "\($0.0)-\($0.1) \($1.count)" }.joined(separator: ", ")
            let moving = matches.joined().count { $0.moment > 0 }
            let shared = guess.shared
            let numbers = String(
                format: "median error %.2f px, focal x%.3f, distortion %.4f %.4f", off[off.count / 2], exp(x[shared]), x[shared + 1],
                x[shared + 2])
            log.append("within \(Int(band)) px, \(countOnFloor()) on the floor, \(moving) moving: \(counts); \(numbers)")
        }

        var result: Result
        {
            let lenses = guess.lenses(x)
            return Result(
                cameras: zip(lenses, guess.cameras).map { $0.camera(like: $1) },
                distortions: lenses.map { Distortion(k1: Float($0.bend.x), k2: Float($0.bend.y)) }, pairs: guess.pairs, matches: matches)
        }
    }
}
