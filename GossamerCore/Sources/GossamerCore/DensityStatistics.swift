import Dispatch
import Foundation
import Metal
import simd

/// Matches `DensityStatistics` in Optimizer.metal.
struct DensityStatistics
{
    var gradientSum: Float = 0, absoluteGradientSum: Float = 0
    var views: UInt32 = 0, everVisible: UInt32 = 0
    var momentStart: Int32 = 0
}
