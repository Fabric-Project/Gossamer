import CoreGraphics
import Foundation
import ImageIO
import Testing

@testable import GossamerCore

@Suite struct WholePhotosTests
{
    @Test func keepsTheSidesOfOnePhotoTogether() throws
    {
        let sides = Panorama.cuts(width: 64)
        let plain = try photo()
        let panorama = try photo()
        defer { [plain, panorama].forEach { try? FileManager.default.removeItem(at: $0.url) } }

        let photos = [plain] + sides.map { PhotoInfo($0, of: panorama) }
        let everySide = Array(1...sides.count)

        #expect(PhotoInfo.wholePhotos(photos, among: Array(photos.indices)) == [[0], everySide])
        #expect(PhotoInfo.wholePhotos(photos, among: [2, 0, 3]) == [[2, 3], [0]])
    }

    private func photo() throws -> PhotoInfo
    {
        let url = FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString).png")
        let context = try #require(
            CGContext(
                data: nil, width: 64, height: 32, bitsPerComponent: 8, bytesPerRow: 0,
                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        let image = try #require(context.makeImage())
        let destination = try #require(CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        try #require(CGImageDestinationFinalize(destination))
        return try PhotoInfo(url)
    }
}
