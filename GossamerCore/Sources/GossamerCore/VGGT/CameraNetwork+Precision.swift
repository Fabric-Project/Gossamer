import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph
import simd

extension CameraNetwork
{
    public enum Precision: Sendable
    {
        /// 32-bit everywhere. Slow, for checking the other one.
        case full
        /// 16-bit weights and products, 32-bit token sums and normalization.
        case half
    }
}
