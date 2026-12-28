import Foundation
import Metal
import simd

extension MTLComputeCommandEncoder
{
    func setValue<T>(_ value: T, index: Int)
    {
        withUnsafeBytes(of: value) { setBytes($0.baseAddress!, length: max($0.count, MemoryLayout<T>.stride), index: index) }
    }

    func setValue<T>(_ values: [T], index: Int)
    {
        values.withUnsafeBytes { setBytes($0.baseAddress!, length: $0.count, index: index) }
    }
}
