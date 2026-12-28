import Foundation
import GossamerCore
import Testing
import simd

extension ColmapSceneTests
{
    struct Expected: Sendable
    {
        var folder, images: String
        var train, test, points: Int
        var firstTest, secondTest: String
        var radius: Float
        var size: SIMD2<Int>
        var focal: SIMD2<Float>
        var row0, translation: SIMD3<Float>
    }
}
