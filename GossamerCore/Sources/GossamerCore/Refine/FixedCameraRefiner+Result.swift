import Accelerate
import Foundation
import GossamerTracking
import Metal
import simd

extension FixedCameraRefiner
{
    struct Result
    {
        var cameras: [Camera]
        var distortions: [Distortion]
        var pairs: [(Int, Int)]
        var matches: [[Match]]

        /// Adds a camera that sees these known points, as the last one.
        mutating func add(_ camera: Camera, _ distortion: Distortion, _ seen: [(point: KnownPoint, feature: Int)])
        {
            let own = cameras.count
            var shared = [[Match]](repeating: [], count: own)
            for (point, feature) in seen
            {
                for view in point.views
                {
                    shared[view.camera].append(Match(moment: point.moment, a: view.feature, b: feature))
                }
            }
            cameras.append(camera)
            distortions.append(distortion)
            pairs += (0..<own).map { ($0, own) }
            matches += shared
        }
    }
}
