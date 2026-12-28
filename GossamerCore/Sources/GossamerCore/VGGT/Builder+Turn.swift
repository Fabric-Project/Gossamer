import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

extension Builder
{
    /// Which patches the tokens after the first `special` are, for turning queries and keys by their position.
    struct Turn: Hashable
    {
        var rows: Int, columns: Int, special: Int
    }
}
