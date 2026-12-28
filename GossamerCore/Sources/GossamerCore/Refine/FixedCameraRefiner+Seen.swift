import Accelerate
import Foundation
import GossamerTracking
import Metal
import simd

extension FixedCameraRefiner
{
    /// Where cameras see features, per moment that was looked at and camera
    struct Seen
    {
        var rows: [Int: Int], cameras: Int, rays: [[SIMD3<Double>]], strips: [Strips]
        func place(_ moment: Int, _ camera: Int) -> Int
        {
            rows[moment]! * cameras + camera
        }
    }
}
