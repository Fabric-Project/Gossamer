import CoreGraphics
import Metal
import simd

struct ResampleUniforms
{
    var column0, column1, offset: SIMD2<Float>
    var stored, output: SIMD2<UInt32>
    var cropOrigin, cropSize: SIMD2<Float>
    var focalOut = SIMD2<Float>(1, 1), centerOut = SIMD2<Float>.zero, focalIn = SIMD2<Float>(1, 1), centerIn = SIMD2<Float>.zero,
        distortion = SIMD2<Float>.zero
    var isBicubic: UInt32, correctsLens: UInt32 = 0, tableSize: UInt32 = 0, keepsMask: UInt32 = 0
    var side = matrix_identity_float3x3
    var circle = SIMD4<Float>.zero
    var rowLength: UInt32 = 0, isBlueFirst: UInt32 = 0 // A row is as long as `stored` if 0.
}
