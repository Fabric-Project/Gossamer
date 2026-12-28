import Dispatch
import Foundation
import Metal
import simd

extension Trainer
{
    struct Target
    {
        var photo, lens: Int
        var exposure: Float
        var camera: Camera
        var pixels: MTLBuffer
        var part = PPISP.Part()
    }
}
