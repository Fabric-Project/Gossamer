import Foundation

extension Data
{
    /// Appends the bytes of `value` as they are in memory.
    mutating func append<Value: BitwiseCopyable>(bytesOf value: Value)
    {
        Swift.withUnsafeBytes(of: value) { append(contentsOf: $0) }
    }
}
