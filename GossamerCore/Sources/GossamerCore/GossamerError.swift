import Foundation
import Metal
import simd

public enum GossamerError: Error
{
    case unsupportedDevice(String)
    case gpu(String)
    case scene(String)
    case model(String)
}
