import CoreVideo
import Metal
import Testing
@testable import GossamerCore

@Suite struct FrameScorerTests {
    /// Random blocks of 18 pixels, moved right. With `isBlurred`, the mean of 9 neighbors.
    private func frame(moved: Int, isBlurred: Bool = false) -> CVPixelBuffer {
        var made: CVPixelBuffer?
        CVPixelBufferCreate(nil, 640, 360, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, [kCVPixelBufferMetalCompatibilityKey: true] as CFDictionary, &made)
        func value(_ x: Int, _ y: Int) -> Int { Int((UInt32(truncatingIfNeeded: (x + 900 - moved) / 18 * 7919 + y / 18 * 104729) &* 2_654_435_761) >> 24) }
        CVPixelBufferLockBaseAddress(made!, [])
        let p = CVPixelBufferGetBaseAddressOfPlane(made!, 0)!.assumingMemoryBound(to: UInt8.self), row = CVPixelBufferGetBytesPerRowOfPlane(made!, 0)
        for y in 0..<360 { for x in 0..<640 { p[y * row + x] = UInt8(isBlurred ? (-4...4).reduce(0) { $0 + value(x + $1, y) } / 9 : value(x, y)) } }
        CVPixelBufferUnlockBaseAddress(made!, [])
        return made!
    }

    @Test func measuresMovementAndSharpness() throws {
        let scorer = try FrameScorer(width: 640, height: 360, gpu: GPU(device: MTLCreateSystemDefaultDevice()!))
        // More than the GPU gets at once. The picture moves 12 pixels, 2 of the small copy's, except in every fourth frame.
        let moves = (0..<70).map { $0 % 4 == 0 ? 0 : 12 }
        var at = 0
        for (i, move) in moves.enumerated() { at += move; try scorer.add(frame(moved: at, isBlurred: i == 69)) }
        try scorer.finish()
        #expect(scorer.scores.count == 70)
        for i in 1..<69 { #expect(scorer.scores[i].movement == (moves[i] == 0 ? 0 : 2 / Float(640 / 6)), "\(i)") }
        #expect(scorer.scores[69].sharpness < 0.5 * scorer.scores[68].sharpness)
    }
}
