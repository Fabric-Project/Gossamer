import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

extension Builder
{
    struct Input
    {
        var name: String
        var tensor: MPSGraphTensor
        var shape: [Int]
        var isWeight: Bool
    }
}
