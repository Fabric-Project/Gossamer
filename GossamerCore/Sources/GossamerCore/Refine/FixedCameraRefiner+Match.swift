import Accelerate
import Foundation
import GossamerTracking
import Metal
import simd

extension FixedCameraRefiner
{
    /// Two features of one moment. The first moment is the empty room.
    struct Match: Hashable { var moment, a, b: Int }
}
