import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct PictureFileTests
{
    private static func image(_ device: MTLDevice, _ width: Int, _ height: Int, seed: UInt64) -> PixelImage
    {
        var random = SeededRandom(state: seed)
        let bytes = (0..<width * height * 4).map { _ in UInt8.random(in: 0...255, using: &random) }
        return PixelImage(pixels: device.makeBuffer(bytes: bytes, length: bytes.count)!, width: width, height: height)
    }

    /// Also when some were read ahead, others not, and some for nothing
    @Test func givesBackWhatWasStored() throws
    {
        let device = MTLCreateSystemDefaultDevice()!
        let file = try PictureFile(device: device)
        let images = (0..<6).map { Self.image(device, 101 + 37 * $0, 53, seed: UInt64($0)) }
        let stored = try images.map { try file.store($0) }
        file.readAhead(stored[1...3].map(\.pixels))
        file.readAhead(stored[2...4].map(\.pixels))
        for k in [4, 2, 0, 5, 1, 3, 2]
        {
            let size = images[k].width * images[k].height * 4
            #expect(stored[k].width == images[k].width && stored[k].height == images[k].height)
            #expect(try stored[k].pixels.buffer().array(of: UInt8.self, count: size) == images[k].photo.rgba)
        }
    }

    /// Moving scenes and phones go on as before.
    @Test func picturesInMemoryStayTheSameBuffers() throws
    {
        let device = MTLCreateSystemDefaultDevice()!
        let image = Self.image(device, 16, 8, seed: 1)
        #expect(try TargetPixels.memory(image.pixels).buffer() === image.pixels)
    }

    @Test func needsRoomOnTheDisk()
    {
        #expect(PictureFile.hasRoom(for: 1, free: 20_000_000_000))
        #expect(!PictureFile.hasRoom(for: 15_000_000_000, free: 20_000_000_000))
    }
}
