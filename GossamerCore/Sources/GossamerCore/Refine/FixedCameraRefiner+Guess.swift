import Foundation
import GossamerTracking
import simd

extension FixedCameraRefiner
{
    /// Cameras to start from, and what numbers change about them
    struct Guess
    {
        /// Per camera: turn (3), move (3), focal length (2), distortion (2). Then what all have in common: focal length, distortion (2).
        static let own = 10, common = 3

        let cameras: [Camera]
        /// The farthest two cameras are 1 apart, and the first one is the origin.
        let start: [Lens]
        let pairs: [(Int, Int)]
        /// Whose focal length the phone told. What all others have in common doesn't change it.
        let isFocalKnown: [Bool]

        /// Where what all have in common begins
        var shared: Int { start.count * Self.own }

        /// `focals` are those that phones told, in pixels of the photos.
        init(_ cameras: [Camera], focals: [Double?])
        {
            self.cameras = cameras
            isFocalKnown = focals.map { $0 != nil }
            let origin = SIMD3<Double>(cameras[0].position)
            let all = cameras.map { SIMD3<Double>($0.position) - origin }
            let unit = 1 / max(all.flatMap { a in all.map { simd_distance(a, $0) } }.max()!, 1e-9)
            let guessed = Self.focals(cameras, focals)
            start = cameras.indices.map { i in
                Lens(
                    rotation: cameras[i].matrix, position: all[i] * unit, focal: SIMD2(repeating: focals[i] ?? guessed[i] * Double(cameras[i].width)),
                    center: SIMD2(cameras[i].center), bend: .zero)
            }
            pairs = cameras.indices.flatMap { i in (i + 1..<max(cameras.count, i + 1)).map { (i, $0) } }
                .filter { simd_dot(cameras[$0.0].rotation.2, cameras[$0.1].rotation.2) > -0.7 } // Opposite sides show nothing in common
        }

        /// As shares of the width. Guesses of the focal length scatter more than cameras do. If some are known, they tell how far off the guesses are.
        private static func focals(_ cameras: [Camera], _ known: [Double?]) -> [Double]
        {
            let offs = zip(cameras, known).compactMap { camera, known in known.map { $0 * 2 / Double(camera.focal.x + camera.focal.y) } }.sorted()
            guard offs.isEmpty else
            {
                return cameras.map { Double($0.focal.x + $0.focal.y) / 2 / Double($0.width) * offs[offs.count / 2] }
            }
            let focals = cameras.map { Double($0.focal.x + $0.focal.y) / 2 / Double($0.width) }
            let usual = focals.sorted()[focals.count / 2]
            guard focals.allSatisfy({ abs($0 / usual - 1) < 0.15 }) else
            {
                return focals
            }
            return Array(repeating: focals.reduce(0, +) / Double(focals.count), count: focals.count)
        }

        func lenses(_ x: [Double]) -> [Lens]
        {
            let shared = shared
            return start.indices.map { i in
                let p = i * Self.own
                var lens = start[i]
                if i > 0
                {
                    lens.rotation = turn(SIMD3(x[p], x[p + 1], x[p + 2])) * lens.rotation
                    lens.position += SIMD3(x[p + 3], x[p + 4], x[p + 5])
                }
                let zoom = x[p + 6] + (isFocalKnown[i] ? 0 : x[shared])
                lens.focal *= SIMD2(exp(zoom + x[p + 7]), exp(zoom - x[p + 7]))
                lens.bend = SIMD2(x[shared + 1] + x[p + 8], x[shared + 2] + x[p + 9])
                return lens
            }
        }
    }
}
