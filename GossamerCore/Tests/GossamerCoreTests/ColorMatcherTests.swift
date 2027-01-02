import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct ColorMatcherTests
{
    @Test func findsTheSameColorsAsTheProcessor() throws
    {
        let gpu = try GPU(device: MTLCreateSystemDefaultDevice()!)
        let count = 400 * 301
        var random = SeededRandom(state: 5)
        let factor = SIMD4<Float>(0.8, 1.1, 0.6, 1)
        let offset = SIMD4<Float>(0.1, -0.05, 0.2, 0)
        var photo: [SIMD4<UInt8>] = []
        var picture: [SIMD4<Float>] = []
        for _ in 0..<count
        {
            let color = SIMD4<UInt8>(truncatingIfNeeded: SIMD4<UInt32>(repeating: UInt32.random(in: 0...UInt32.max, using: &random)) &>> [0, 8, 16, 24])
            let noise = Float.random(in: -0.1...0.1, using: &random)
            photo.append(color)
            picture.append(SIMD4<Float>(color) / 255 * factor + offset + noise)
        }
        let from = try #require(gpu.device.makeBuffer(bytes: photo, length: count * 4))
        let to = try #require(gpu.device.makeBuffer(bytes: picture, length: count * 16))
        let result = try ColorMatcher(gpu: gpu).encode(photo: from, picture: to, pixels: count)
        try gpu.commit(wait: true)
        let found = result.contents().assumingMemoryBound(to: SIMD4<UInt8>.self)
        let fit = ColorFit(count) { (SIMD4<Float>(photo[$0]) / 255, picture[$0]) }
        var most = 0
        for i in 0..<count
        {
            let color: SIMD4<Float> = fit.apply(SIMD4<Float>(photo[i]) / 255)
            let right = (simd_clamp(color, .zero, .one) * 255).rounded(.toNearestOrEven)
            for c in 0..<3
            {
                most = max(most, abs(Int(found[i][c]) - Int(right[c])))
            }
            #expect(found[i].w == photo[i].w)
        }
        #expect(most <= 1)
    }
}
