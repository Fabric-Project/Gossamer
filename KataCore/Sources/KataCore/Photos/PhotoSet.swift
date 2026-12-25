import Foundation
import Metal

/// The photos of one scene. Decodes a few at a time, and keeps decoded ones while there is room, because most are needed twice.
public final class PhotoSet {
    public let infos: [PhotoInfo]
    let processor: ImageProcessor
    /// Bytes of decoded photos to keep.
    private let room: Int
    private var kept: [Int: DecodedPhoto] = [:]
    private var used = 0
    private static let atOnce = 16

    public convenience init(_ infos: [PhotoInfo], device: MTLDevice) throws { try self.init(infos, processor: ImageProcessor(gpu: GPU(device: device))) }

    init(_ infos: [PhotoInfo], processor: ImageProcessor, room: Int = Int(ProcessInfo.processInfo.physicalMemory / 5)) {
        (self.infos, self.processor, self.room) = (infos, processor, room)
    }

    /// The photo's size with its longest side at most `limit`. Never larger than the photo.
    func size(_ i: Int, longestSide limit: Int?) -> (width: Int, height: Int) {
        let (w, h) = (infos[i].width, infos[i].height)
        guard let limit, max(w, h) > limit else { return (w, h) }
        let scale = Double(limit) / Double(max(w, h))
        return (max(1, Int((Double(w) * scale).rounded())), max(1, Int((Double(h) * scale).rounded())))
    }

    /// Calls `body` with a few finished images at a time, in order.
    func process(_ photos: [Int], _ request: (Int) -> (view: ImageProcessor.View, width: Int, height: Int),
                 _ body: ([(photo: Int, image: PixelImage)]) throws -> Void) throws {
        for start in stride(from: 0, to: photos.count, by: Self.atOnce) {
            let batch = Array(photos[start..<min(start + Self.atOnce, photos.count)])
            let decoded = try decode(batch)
            let images = try processor.process(zip(batch, decoded).map { i, photo in
                let r = request(i)
                return (photo, r.view, r.width, r.height)
            })
            try body(Array(zip(batch, images)))
        }
    }

    /// Whole photos, resized.
    func resized(_ photos: [Int], longestSide limit: Int?, _ body: ([(photo: Int, image: PixelImage)]) throws -> Void) throws {
        try process(photos, { i in
            let size = self.size(i, longestSide: limit)
            return (.crop(origin: .zero, size: [Float(self.infos[i].width), Float(self.infos[i].height)]), size.width, size.height)
        }, body)
    }

    func forget() { (kept, used) = ([:], 0) }

    private func decode(_ photos: [Int]) throws -> [DecodedPhoto] {
        let missing = photos.filter { kept[$0] == nil }, infos = infos
        nonisolated(unsafe) let device = processor.gpu.device
        let new = Dictionary(uniqueKeysWithValues: zip(missing, try concurrentMap(missing.count) { k in
            try autoreleasepool { try DecodedPhoto(infos[missing[k]], device: device) }
        }))
        let result = photos.map { kept[$0] ?? new[$0]! }
        for (i, photo) in new where used + photo.pixels.length <= room {
            kept[i] = photo
            used += photo.pixels.length
        }
        return result
    }
}
