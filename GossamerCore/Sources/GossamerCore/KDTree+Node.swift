import Dispatch
import Foundation
import simd

extension KDTree
{
    struct Node
    {
        var position: SIMD3<Float>
        var index: Int32
        var axis: Int32
    }
}
