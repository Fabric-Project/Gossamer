import AVFoundation
import Metal
import Synchronization

extension Movie
{
    struct Read<Value: Sendable>: Sendable { var value: Value, start: Double }
}
