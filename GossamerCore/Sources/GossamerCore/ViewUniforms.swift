import Metal
import simd

/// Matches `Uniforms` in Common.metal.
struct ViewUniforms
{
    var row0, row1, row2: SIMD4<Float>
    var focal, center: SIMD2<Float>
    var size, tiles: SIMD2<UInt32>
    var background, eye: SIMD4<Float>
    var minAlpha, stopTransmittance, coverage: Float
    var splatCount, pairCount, degree: UInt32
    var sliceLength: UInt32
    var time: Float
    var nearness: Float
    var dropout: Float
    var seed: UInt32

    init(_ camera: Camera, settings: RenderSettings, splatCount: Int, degree: Int)
    {
        row0 = SIMD4(camera.rotation.0, camera.translation.x)
        row1 = SIMD4(camera.rotation.1, camera.translation.y)
        row2 = SIMD4(camera.rotation.2, camera.translation.z)
        focal = camera.focal
        center = camera.center
        size = SIMD2(UInt32(camera.width), UInt32(camera.height))
        tiles = (size &+ SIMD2(15, 7)) / SIMD2(16, 8)
        background = SIMD4(settings.background, 0)
        eye = SIMD4(camera.position, 0)
        minAlpha = settings.minAlpha
        stopTransmittance = settings.stopTransmittance
        coverage = settings.coverage
        sliceLength = UInt32(settings.sliceLength)
        time = camera.time
        nearness = settings.nearness
        dropout = settings.dropout
        seed = settings.seed
        self.splatCount = UInt32(splatCount)
        pairCount = 0
        self.degree = UInt32(degree)
    }

    var tileCount: Int { Int(tiles.x * tiles.y) }
    /// At most this many slices exist, since only lists longer than a slice are cut, and each tile has at most one slice that isn't full.
    var sliceLimit: Int
    {
        let fullSlices = Int(pairCount) / Int(sliceLength)
        return fullSlices + min(fullSlices, tileCount)
    }
    var pixelCount: Int { Int(size.x * size.y) }
}
