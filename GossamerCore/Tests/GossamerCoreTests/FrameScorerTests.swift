import CoreVideo
import Metal
import Testing

@testable import GossamerCore

@Suite struct FrameScorerTests
{
    /// Random blocks of 18 pixels, moved right. With `isBlurred`, the mean of 9 neighbors.
    private func frame(moved: Int, isBlurred: Bool = false) -> CVPixelBuffer
    {
        var made: CVPixelBuffer?
        CVPixelBufferCreate(
            nil, 640, 360, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, [kCVPixelBufferMetalCompatibilityKey: true] as CFDictionary,
            &made)
        func value(_ x: Int, _ y: Int) -> Int
        { // Mixed well, or the pattern nearly repeats and seems to have moved elsewhere
            var h = UInt32(truncatingIfNeeded: (x + 900 - moved) / 18 * 7919 + y / 18 * 104729)
            for _ in 0..<2
            {
                h = (h ^ h >> 16) &* 0x45d9f3b
            }
            return Int((h ^ h >> 16) & 255)
        }
        CVPixelBufferLockBaseAddress(made!, [])
        let p = CVPixelBufferGetBaseAddressOfPlane(made!, 0)!.assumingMemoryBound(to: UInt8.self)
        let row = CVPixelBufferGetBytesPerRowOfPlane(made!, 0)
        for y in 0..<360
        {
            if y % 18 > 0
            {
                memcpy(p + y * row, p + (y - 1) * row, 640)
                continue
            } // The pattern's patches are 18 pixels high.
            for x in 0..<640
            {
                p[y * row + x] = UInt8(isBlurred ? (-4...4).reduce(0) { $0 + value(x + $1, y) } / 9 : value(x, y))
            }
        }
        CVPixelBufferUnlockBaseAddress(made!, [])
        return made!
    }

    @Test func measuresMovementAndSharpness() throws
    {
        let scorer = try FrameScorer(width: 640, height: 360, gpu: GPU(device: MTLCreateSystemDefaultDevice()!))
        // More than the GPU gets at once. The picture moves 12 pixels, 2 of the small copy's, except in every fourth frame.
        let moves = (0..<70).map { $0 % 4 == 0 ? 0 : 12 }
        var at = 0
        for (i, move) in moves.enumerated()
        {
            at += move
            try scorer.add(frame(moved: at, isBlurred: i == 69))
        }
        try scorer.finish()
        #expect(scorer.scores.count == 70)
        for i in 1..<69
        {
            #expect(scorer.scores[i].movement == (moves[i] == 0 ? 0 : 2 / Float(640 / 6)), "\(i)")
        }
        #expect(scorer.scores[69].sharpness < 0.5 * scorer.scores[68].sharpness)
    }

    /// From one frame to the next, a slow picture moves by less than a pixel of the small copy, which is 6 of the frame's.
    @Test(arguments: [30.0, 60, 240]) func slowMovementCounts(rate: Double) throws
    {
        let scorer = try FrameScorer(
            width: 640, height: 360, gpu: GPU(device: MTLCreateSystemDefaultDevice()!), spans: FrameScorer.spans(rate: rate))
        // A second each of 30 pixels, none, 360 and 30 again
        let seconds = [30.0, 0, 360, 30]
        let count = Int(rate)
        var at = 0.0
        for speed in seconds
        {
            for _ in 0..<count
            {
                at += speed / rate
                try scorer.add(frame(moved: Int(at.rounded())))
            }
        }
        try scorer.finish()
        for (k, speed) in seconds.enumerated()
        {
            // Without the start of each, where frames from before still count
            let some = scorer.scores[k * count + count / 4..<(k + 1) * count]
            let moved = some.reduce(0) { $0 + $1.movement } * 636
            // Each quarter of a second is measured to half a small pixel.
            #expect(abs(Double(moved) - 0.75 * speed) <= (speed == 0 ? 0.01 : 9 + 0.05 * speed), "second \(k): \(moved)")
            if speed > 0
            {
                #expect(moved > 0)
            }
        }
    }
}
