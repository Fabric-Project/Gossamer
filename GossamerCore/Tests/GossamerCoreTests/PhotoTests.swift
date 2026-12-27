import CoreGraphics
import Foundation
import ImageIO
import Metal
import Testing
import simd
@testable import GossamerCore

/// Resizing on the CPU, written straight from the documented algorithms, to check the GPU against.
extension Photo {
    /// Filters columns, then rows, without rounding in between.
    private func resized(_ w: Int, _ h: Int, support: Double, _ kernel: (Double) -> Double) -> Photo {
        func taps(_ input: Int, _ output: Int) -> [(first: Int, weights: [Float])] {
            let scale = Double(input) / Double(output), stretch = max(scale, 1), reach = support * stretch
            return (0..<output).map { i in
                let center = (Double(i) + 0.5) * scale, first = max(0, Int(center - reach + 0.5)), end = min(input, Int(center + reach + 0.5))
                let weights = (first..<end).map { kernel(abs((Double($0) + 0.5 - center) / stretch)) }, sum = weights.reduce(0, +)
                return (first, weights.map { Float($0 / sum) })
            }
        }
        let columns = taps(width, w), rows = taps(height, h)
        var narrow = [Float](repeating: 0, count: w * height * 3), output = [UInt8](repeating: 255, count: w * h * 4)
        rgba.withUnsafeBufferPointer { source in
            for y in 0..<height { for (x, tap) in columns.enumerated() { for (k, weight) in tap.weights.enumerated() { for c in 0..<3 {
                narrow[(y * w + x) * 3 + c] += weight * Float(source[(y * width + tap.first + k) * 4 + c])
            } } } }
        }
        for (y, tap) in rows.enumerated() { for x in 0..<w { for c in 0..<3 {
            var sum: Float = 0
            for (k, weight) in tap.weights.enumerated() { sum += weight * narrow[((tap.first + k) * w + x) * 3 + c] }
            output[(y * w + x) * 4 + c] = UInt8(min(max(sum + 0.5, 0), 255))
        } } }
        return Photo(width: w, height: h, rgba: output)
    }

    func referenceBicubic(_ w: Int, _ h: Int) -> Photo {
        resized(w, h, support: 2) { x in x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? (((x - 5) * x + 8) * x - 4) * -0.5 : 0 }
    }

    func referenceTriangle(_ w: Int, _ h: Int) -> Photo { resized(w, h, support: 1) { max(0, 1 - $0) } }

    /// Largest and mean difference of any channel in steps of 1/255, and the share of values that differ by more than 2.
    func difference(_ other: Photo) -> (largest: Int, mean: Double, off: Double) {
        precondition(width == other.width && height == other.height)
        var largest = 0, sum = 0, off = 0
        for i in rgba.indices where i % 4 < 3 { let d = abs(Int(rgba[i]) - Int(other.rgba[i])); largest = max(largest, d); sum += d; off += d > 2 ? 1 : 0 }
        let count = Double(width * height * 3)
        return (largest, Double(sum) / count, Double(off) / count)
    }

    /// What a lens with `distortion` would have made of this photo, which `camera` took without one. Zoomed in by `zoom` to stay inside it.
    func bent(_ distortion: Distortion, _ camera: Camera, zoom: Float) -> Photo {
        var output = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0..<height { for x in 0..<width {
            let ray = distortion.undo((SIMD2(Float(x), Float(y)) + 0.5 - camera.center) / (camera.focal * zoom)), at = ray * camera.focal + camera.center - 0.5
            let x0 = Int(at.x.rounded(.down)), y0 = Int(at.y.rounded(.down)), f = at - SIMD2(Float(x0), Float(y0))
            func weights(_ f: Float) -> [Float] { (-1...2).map { let d = abs(Float($0) - f); return d < 1 ? (1.5 * d - 2.5) * d * d + 1 : d < 2 ? (((d - 5) * d + 8) * d - 4) * -0.5 : 0 } }
            let wx = weights(f.x), wy = weights(f.y)
            var sum = SIMD3<Float>.zero
            for j in 0..<4 { for i in 0..<4 {
                let p = (min(max(y0 + j - 1, 0), height - 1) * width + min(max(x0 + i - 1, 0), width - 1)) * 4
                sum += wx[i] * wy[j] * SIMD3(Float(rgba[p]), Float(rgba[p + 1]), Float(rgba[p + 2]))
            } }
            for c in 0..<3 { output[(y * width + x) * 4 + c] = UInt8(min(max(sum[c] + 0.5, 0), 255)) }
        } }
        return Photo(width: width, height: height, rgba: output)
    }
}

@Suite(.enabled(if: Benchmark.isDownloaded)) struct PhotoTests {
    static let url = Benchmark.root.appending(path: "tandt_db/tandt/truck/images/000001.jpg")
    private let processor = try! ImageProcessor(gpu: GPU(device: MTLCreateSystemDefaultDevice()!))

    private func temporary(_ name: String) -> URL { FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString)-\(name)") }

    private func whole(_ url: URL, width: Int? = nil, height: Int? = nil) throws -> Photo {
        let info = try PhotoInfo(url), decoded = try DecodedPhoto(info, device: processor.gpu.device)
        return try processor.process([(decoded, .crop(origin: .zero, size: [Float(info.width), Float(info.height)]), width ?? info.width, height ?? info.height)])[0].photo
    }

    @Test func fullSizeKeepsEveryValue() throws {
        #expect(try whole(Self.url).rgba == Photo(contentsOf: Self.url).rgba)
    }

    @Test func resizingMatchesTheReference() throws {
        let photo = try Photo(contentsOf: Self.url)
        for (w, h) in [(336, 182), (700, 400), (1300, 700)] {
            let d = try whole(Self.url, width: w, height: h).difference(photo.referenceBicubic(w, h))
            #expect(d.largest <= 1 && d.mean < 0.01, "\(w)x\(h): \(d)")
        }
        let image = try processor.upload(photo)
        for scale in [2, 4] {
            let small = try processor.shrink([image], by: scale)[0].photo, d = small.difference(photo.referenceTriangle(small.width, small.height))
            #expect(small.width == (scale == 2 ? 490 : 245) && d.largest <= 1 && d.mean < 0.01, "1/\(scale): \(small.width) \(d)")
        }
    }

    /// Photos tagged with other color spaces must come out as macOS itself converts them.
    @Test(arguments: [CGColorSpace.displayP3, CGColorSpace.adobeRGB1998, CGColorSpace.rommrgb].map { $0 as String }) func convertsColorsLikeMacOS(name: String) throws {
        let photo = try Photo(contentsOf: Self.url), space = CGColorSpace(name: name as CFString)!, url = temporary("color.png")
        defer { try? FileManager.default.removeItem(at: url) }
        let image = CGImage(width: photo.width, height: photo.height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: photo.width * 4, space: space,
                            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue), provider: CGDataProvider(data: Data(photo.rgba) as CFData)!,
                            decode: nil, shouldInterpolate: false, intent: .relativeColorimetric)!
        let file = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil)!
        CGImageDestinationAddImage(file, image, nil)
        #expect(CGImageDestinationFinalize(file))
        var bytes = [UInt8](repeating: 0, count: photo.rgba.count)
        bytes.withUnsafeMutableBytes {
            let context = CGContext(data: $0.baseAddress, width: photo.width, height: photo.height, bitsPerComponent: 8, bytesPerRow: photo.width * 4,
                                    space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
            context.setRenderingIntent(.relativeColorimetric)
            context.draw(image, in: CGRect(x: 0, y: 0, width: photo.width, height: photo.height))
        }
        let result = try whole(url), d = result.difference(Photo(width: photo.width, height: photo.height, rgba: bytes))
        #expect(d.mean < 0.2 && d.off < 0.003, "\(name): \(d)")
        #expect(result.difference(photo).mean > 1, "the file's profile must have an effect")
    }

    /// All 8 ways a camera can note how it was held, compared with how macOS turns the photo.
    /// Colors are linear, and may be brighter than white.
    @Test(arguments: [("exr", CGColorSpace.extendedLinearSRGB as String), ("tiff", CGColorSpace.linearSRGB as String)]) func readsLinearLight(type: String, name: String) throws {
        let isEXR = type == "exr", width = 256, height = 16, url = temporary("light." + type), space = CGColorSpace(name: name as CFString)!
        defer { try? FileManager.default.removeItem(at: url) }
        // All 256 values of gray. Of the last rows in EXR, half is 8 times as bright as white.
        func light(_ x: Int, _ y: Int) -> Float { let v = Float(x) / 255; return isEXR && y >= 12 && x >= 128 ? 8 : v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4) }
        var image: CGImage
        let floats: [Float] = (0..<height).flatMap { y in (0..<width).flatMap { x in [light(x, y), light(x, y), light(x, y), Float(1)] } }
        if isEXR {
            image = CGImage(width: width, height: height, bitsPerComponent: 32, bitsPerPixel: 128, bytesPerRow: width * 16, space: space,
                            bitmapInfo: [CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue), .floatComponents, .byteOrder32Little],
                            provider: CGDataProvider(data: floats.withUnsafeBytes { Data($0) } as CFData)!, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
        } else {
            image = CGImage(width: width, height: height, bitsPerComponent: 16, bitsPerPixel: 64, bytesPerRow: width * 8, space: space,
                            bitmapInfo: [CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue), .byteOrder16Little],
                            provider: CGDataProvider(data: floats.map { UInt16($0 * 65535 + 0.5) }.withUnsafeBytes { Data($0) } as CFData)!, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
        }
        let file = CGImageDestinationCreateWithURL(url as CFURL, (isEXR ? "com.ilm.openexr-image" : "public.tiff") as CFString, 1, nil)!
        CGImageDestinationAddImage(file, image, nil)
        #expect(CGImageDestinationFinalize(file))
        let read = try whole(url)
        for y in [0, 15] { for x in 0..<width {
            let expected = light(x, y) > 1 ? 255 : x
            #expect(abs(Int(read.rgba[(y * width + x) * 4]) - expected) <= 1, "\(x), \(y)")
        } }
    }

    @Test func turnsPhotosUpright() throws {
        let photo = try Photo(contentsOf: Self.url).referenceTriangle(200, 112)
        for value in UInt32(1)...8 {
            let url = temporary("turned.png")
            defer { try? FileManager.default.removeItem(at: url) }
            try photo.writePNG(to: url)
            let turned = temporary("turned2.png")
            defer { try? FileManager.default.removeItem(at: turned) }
            let source = CGImageSourceCreateWithURL(url as CFURL, nil)!, file = CGImageDestinationCreateWithURL(turned as CFURL, "public.png" as CFString, 1, nil)!
            CGImageDestinationAddImageFromSource(file, source, 0, [kCGImagePropertyOrientation: value] as CFDictionary)
            #expect(CGImageDestinationFinalize(file))
            let info = try PhotoInfo(turned)
            #expect(info.orientation.rawValue == value && info.width == (value >= 5 ? 112 : 200))
            let expected = CGImageSourceCreateThumbnailAtIndex(CGImageSourceCreateWithURL(turned as CFURL, nil)!, 0,
                [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true, kCGImageSourceThumbnailMaxPixelSize: 200] as CFDictionary)!
            let copy = temporary("expected.png")
            defer { try? FileManager.default.removeItem(at: copy) }
            let out = CGImageDestinationCreateWithURL(copy as CFURL, "public.png" as CFString, 1, nil)!
            CGImageDestinationAddImage(out, expected, nil)
            #expect(CGImageDestinationFinalize(out))
            let d = try whole(turned).difference(Photo(contentsOf: copy))
            #expect(d.mean < 0.5, "orientation \(value): \(d)")
        }
    }

    @Test func distortionCanBeUndone() {
        for lens in [Distortion(k1: -0.2, k2: 0.03), Distortion(k1: 0.1, k2: -0.01), Distortion(k1: -0.05)] {
            for ray in [SIMD2<Float>(0, 0), [0.3, -0.2], [-0.7, 0.5], [0, 0.9]] { #expect(simd_distance(lens.undo(lens.apply(ray)), ray) < 1e-5) }
        }
    }

    /// Bends a real photo as a lens would, then straightens it.
    @Test func correctedPhotoMatchesTheOriginal() throws {
        let photo = try Photo(contentsOf: Self.url), camera = Camera(focal: [580, 580], center: [489.5, 273], width: photo.width, height: photo.height)
        for (lens, zoom) in [(Distortion(k1: -0.15, k2: 0.02), Float(1.25)), (Distortion(k1: 0.08), 1)] {
            let url = temporary("bent.png")
            defer { try? FileManager.default.removeItem(at: url) }
            let bent = photo.bent(lens, camera, zoom: zoom)
            try bent.writePNG(to: url)
            var taken = camera
            taken.focal *= zoom
            let ideal = lens.corrected(taken), info = try PhotoInfo(url), decoded = try DecodedPhoto(info, device: processor.gpu.device)
            let result = try processor.process([(decoded, .corrected(camera: taken, distortion: lens, ideal: ideal), photo.width, photo.height)])[0].photo
            // The same view cut from the original, and what happens without the correction.
            let share = camera.focal / ideal.focal, size = SIMD2(Float(photo.width), Float(photo.height)) * share
            func cut(_ p: Photo) throws -> Photo {
                let copy = temporary("cut.png")
                defer { try? FileManager.default.removeItem(at: copy) }
                try p.writePNG(to: copy)
                let decoded = try DecodedPhoto(PhotoInfo(copy), device: processor.gpu.device)
                return try processor.process([(decoded, .crop(origin: camera.center - size / 2, size: size), photo.width, photo.height)])[0].photo
            }
            let expected = try cut(photo), good = ImageQuality(result, expected).psnr, bad = ImageQuality(try cut(bent), expected).psnr
            #expect(good > 32 && good > bad + 10, "\(good) dB corrected, \(bad) dB not")
        }
    }
}
