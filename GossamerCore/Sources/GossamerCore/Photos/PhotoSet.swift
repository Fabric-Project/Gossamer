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

    /// Photos that are in no file.
    init(_ infos: [PhotoInfo], decoded: [DecodedPhoto], processor: ImageProcessor) {
        (self.infos, self.processor, room) = (infos, processor, 0)
        kept = Dictionary(uniqueKeysWithValues: zip(infos.indices, decoded))
    }

    /// The photo's size with its longest side at most `limit`. Never larger than the photo.
    func size(_ i: Int, longestSide limit: Int?) -> (width: Int, height: Int) {
        let (w, h) = (infos[i].width, infos[i].height)
        guard let limit, max(w, h) > limit else { return (w, h) }
        let scale = Double(limit) / Double(max(w, h))
        return (max(1, Int((Double(w) * scale).rounded())), max(1, Int((Double(h) * scale).rounded())))
    }

    /// Calls `body` with a few finished images at a time, in order.
    func process(_ photos: [Int], _ request: (Int) -> (view: ImageProcessor.View, width: Int, height: Int), gain: ((Int) -> SIMD3<Float>)? = nil,
                 _ body: ([(photo: Int, image: PixelImage)]) throws -> Void) throws {
        for start in stride(from: 0, to: photos.count, by: Self.atOnce) {
            let batch = Array(photos[start..<min(start + Self.atOnce, photos.count)])
            let decoded = try decode(batch)
            let images = try processor.process(zip(batch, decoded).map { i, photo in
                let r = request(i)
                return (photo, r.view, r.width, r.height)
            }, gains: gain.map { batch.map($0) })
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
        let files = missing.filter { infos[$0].time == nil }
        var new = Dictionary(uniqueKeysWithValues: zip(files, try concurrentMap(files.count) { k in
            try autoreleasepool { try DecodedPhoto(infos[files[k]], device: device) }
        }))
        // Neighboring frames of a movie are quicker to read together.
        var runs: [[Int]] = []
        for i in missing where infos[i].time != nil {
            if let last = runs.last, last.count < 4, infos[last[0]].url == infos[i].url { runs[runs.count - 1].append(i) } else { runs.append([i]) }
        }
        let groups = runs
        for (group, photos) in zip(groups, try concurrentMap(groups.count, { k in
            try autoreleasepool {
                try zip(groups[k], Movie.frames(infos[groups[k][0]].url, groups[k].map { infos[$0].time! })).map { try DecodedPhoto($1, infos[$0], device: device) }
            }
        })) { for (i, photo) in zip(group, photos) { new[i] = photo } }
        let result = photos.map { kept[$0] ?? new[$0]! }
        for (i, photo) in new where used + photo.pixels.length <= room {
            kept[i] = photo
            used += photo.pixels.length
        }
        return result
    }
}
