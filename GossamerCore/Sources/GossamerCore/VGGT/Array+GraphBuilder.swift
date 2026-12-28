import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

extension [Int]
{
    var ns: [NSNumber] { map { NSNumber(value: $0) } }
}
