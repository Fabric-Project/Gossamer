import CoreGraphics
import Foundation
import ImageIO
import Testing

@testable import GossamerCore

struct PhotoDetailsTests
{
    @Test func showsHowAPhotoWasTakenButNotWhere() async throws
    {
        let url = FileManager.default.temporaryDirectory.appending(path: "\(UUID().uuidString).jpg")
        defer { try? FileManager.default.removeItem(at: url) }
        let context = try #require(
            CGContext(
                data: nil, width: 64, height: 48, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        let file = try #require(CGImageDestinationCreateWithURL(url as CFURL, "public.jpeg" as CFString, 1, nil))
        CGImageDestinationAddImage(
            file, try #require(context.makeImage()),
            [
                kCGImagePropertyTIFFDictionary: [kCGImagePropertyTIFFModel: "Some Camera"],
                kCGImagePropertyExifDictionary: [
                    kCGImagePropertyExifExposureTime: 0.004, kCGImagePropertyExifFNumber: 2.8, kCGImagePropertyExifISOSpeedRatings: [200],
                    kCGImagePropertyExifFocalLength: 35, kCGImagePropertyExifDateTimeOriginal: "2026:01:13 09:29:36"
                ],
                kCGImagePropertyGPSDictionary: [
                    kCGImagePropertyGPSLatitude: 12.3456, kCGImagePropertyGPSLatitudeRef: "N", kCGImagePropertyGPSLongitude: 65.4321,
                    kCGImagePropertyGPSLongitudeRef: "E"
                ]
            ] as CFDictionary)
        #expect(CGImageDestinationFinalize(file))

        let photo = try #require(try PhotoInfo.collect([url], adding: [], lens: .automatic) { _ in }.photos.first)
        let details = await photo.details()
        let named = Dictionary(uniqueKeysWithValues: details.map { ($0.name, $0.value) })
        #expect(named["Size"] == "64 × 48")
        #expect(named["Camera"] == "Some Camera")
        #expect(named["Shutter"] == "1/250 s")
        #expect(named["Aperture"]?.hasPrefix("f/2") == true)
        #expect(named["ISO"] == "200")
        #expect(named["Taken"] == "2026-01-13 09:29")
        #expect(!details.contains { $0.value.contains("12.3") || $0.value.contains("65.4") })
    }
}
