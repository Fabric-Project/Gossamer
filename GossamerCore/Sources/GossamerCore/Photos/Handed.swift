import AVFoundation
import Metal
import Synchronization

final class Handed<Value>: @unchecked Sendable
{
    var value: Value
    init(_ value: Value)
    {
        self.value = value
    }
}
