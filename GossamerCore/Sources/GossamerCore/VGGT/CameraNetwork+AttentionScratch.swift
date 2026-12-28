import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph
import simd

extension CameraNetwork
{
    /// Room for the queries, keys, values and result of attention between all tokens.
    struct AttentionScratch
    {
        let q, k, v, mixed: MTLBuffer, type: MPSDataType
        init(_ network: CameraNetwork, tokens: Int, dim: Int, full: Bool = false) throws
        {
            type = full ? .float32 : network.type
            func make() throws -> MTLBuffer
            {
                try network.makeBuffer(tokens * dim * CameraNetwork.size(full ? .float32 : network.type))
            }
            q = try make()
            k = try make()
            v = try make()
            mixed = try make()
        }
    }
}
