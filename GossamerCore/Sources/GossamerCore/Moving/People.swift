import CoreGraphics
import Metal
import Vision

/// Finds people in pictures with macOS's own networks. They need no empty room to compare with, which people who hardly move spoil.
enum People {
    /// 1 where somebody is, or nil if nobody is. One of the two networks may miss somebody that the other finds.
    static func mask(_ image: CGImage, width: Int, height: Int) -> [UInt8]? {
        let outline = VNGeneratePersonSegmentationRequest(), each = VNGeneratePersonInstanceMaskRequest()
        outline.qualityLevel = .accurate
        outline.outputPixelFormat = kCVPixelFormatType_OneComponent8
        let handler = VNImageRequestHandler(cgImage: image)
        try? handler.perform([outline])
        try? handler.perform([each])
        var mask = [UInt8](repeating: 0, count: width * height)
        if let found = outline.results?.first?.pixelBuffer { add(found, to: &mask, width, height, UInt8.self) { $0 > 127 } }
        if let found = each.results?.first, let all = try? found.generateScaledMaskForImage(forInstances: found.allInstances, from: handler) {
            add(all, to: &mask, width, height, Float.self) { $0 > 0.5 }
        }
        return mask.contains(1) ? mask : nil
    }

    static func mask(_ picture: PixelImage) -> [UInt8]? {
        let (w, h) = (picture.width, picture.height), data = Data(bytes: picture.pixels.contents(), count: w * h * 4)
        guard let provider = CGDataProvider(data: data as CFData),
              let image = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue), provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { return nil }
        return mask(image, width: w, height: h)
    }

    /// Both networks' results cover the whole picture, at sizes of their own.
    private static func add<T>(_ found: CVPixelBuffer, to mask: inout [UInt8], _ width: Int, _ height: Int, _ type: T.Type, _ isSomebody: (T) -> Bool) {
        CVPixelBufferLockBaseAddress(found, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(found, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(found) else { return }
        let (w, h, bytes) = (CVPixelBufferGetWidth(found), CVPixelBufferGetHeight(found), CVPixelBufferGetBytesPerRow(found))
        for y in 0..<height {
            let row = (base + (2 * y + 1) * h / (2 * height) * bytes).assumingMemoryBound(to: T.self)
            for x in 0..<width where isSomebody(row[(2 * x + 1) * w / (2 * width)]) { mask[y * width + x] = 1 }
        }
    }

    /// Prepares pictures of one camera so that the middle value of each pixel is the room's: where somebody is, it is made black and white in turns.
    /// Changes `pixels`, RGBA. Returns 1 where the room is hardly ever seen, whose pixels stay as they are.
    static func remove(_ masks: [[UInt8]?], from pixels: [MTLBuffer]) -> [UInt8] {
        let count = pixels[0].length / 4, needed = max(2, pixels.count / 10), chunks = 64
        var hidden = [UInt8](repeating: 0, count: count)
        nonisolated(unsafe) let values = pixels.map { $0.contents().assumingMemoryBound(to: UInt32.self) }
        hidden.withUnsafeMutableBufferPointer { hidden in
            nonisolated(unsafe) let hidden = hidden
            DispatchQueue.concurrentPerform(iterations: chunks) { chunk in
                for i in count * chunk / chunks..<count * (chunk + 1) / chunks {
                    var covered = 0
                    for case let mask? in masks where mask[i] == 1 { covered += 1 }
                    if covered == 0 { continue }
                    if masks.count - covered < needed { hidden[i] = 1; continue }
                    var isWhite = false
                    for (k, mask) in masks.enumerated() where mask?[i] == 1 { values[k][i] = isWhite ? .max : 0; isWhite.toggle() }
                }
            }
        }
        return hidden
    }
}
