import Metal
import simd

extension MovingGPU
{
    // These match Moving.metal.
    struct Spread { var size: SIMD2<UInt32>, direction: SIMD2<Int32>, radius: Int32, grows: UInt32 }
}
