import Foundation
import GossamerTracking
import simd

extension Camera
{
    var matrix: simd_double3x3 { simd_double3x3(rows: [SIMD3(rotation.0), SIMD3(rotation.1), SIMD3(rotation.2)]) }
}
