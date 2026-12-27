import Foundation
import Metal

/// The photos of one scene. Decodes a few at a time, and keeps decoded ones while there is room, because most are needed twice.
public final class PhotoSet {
    public let infos: [PhotoInfo]
    let processor: ImageProcessor
    /// Bytes of decoded photos to keep.
    private let room: Int
    /// By the number of the first photo from the same file or frame, which `sources` tells for each
    private var kept: [Int: DecodedPhoto] = [:]
    private let sources: [Int]
    private var used = 0
    private var atOnce: Int { infos.contains { $0.cut != nil } ? 48 : 16 }

    public convenience init(_ infos: [PhotoInfo], device: MTLDevice) throws { try self.init(infos, processor: ImageProcessor(gpu: GPU(device: device))) }

    init(_ infos: [PhotoInfo], processor: ImageProcessor, room: Int = Int(ProcessInfo.processInfo.physicalMemory / 5)) {
        (self.infos, self.processor, self.room) = (infos, processor, room)
        var first: [String: Int] = [:]
        sources = infos.enumerated().map { i, info in
            if let known = first[info.source] { return known }
            first[info.source] = i
            return i
        }
    }

    /// Photos that are in no file.
    init(_ infos: [PhotoInfo], decoded: [DecodedPhoto], processor: ImageProcessor) {
        (self.infos, self.processor, room, sources) = (infos, processor, 0, Array(infos.indices))
        kept = Dictionary(uniqueKeysWithValues: zip(infos.indices, decoded))
    }

    /// The photo's size with its longest side at most `limit`. Never larger than the photo. All parts of one photo shrink alike.
    func size(_ i: Int, longestSide limit: Int?) -> (width: Int, height: Int) {
        let (w, h) = (infos[i].width, infos[i].height)
        let longest = infos[i].cut?.largest ?? max(w, h)
        guard let limit, longest > limit else { return (w, h) }
        let scale = Double(limit) / Double(longest)
        return (max(1, Int((Double(w) * scale).rounded())), max(1, Int((Double(h) * scale).rounded())))
    }

    /// Calls `body` with a few finished images at a time, in order. `lens` tells the lens of fisheye photos, if it is known better than at first.
    func process(_ photos: [Int], lens: (Int) -> Fisheye? = { _ in nil }, _ request: (Int) -> (view: ImageProcessor.View, width: Int, height: Int),
                 _ body: ([(photo: Int, image: PixelImage)]) throws -> Void) throws {
        let atOnce = atOnce
        for start in stride(from: 0, to: photos.count, by: atOnce) {
            let batch = Array(photos[start..<min(start + atOnce, photos.count)])
            let decoded = try decode(batch)
            let images = try processor.process(zip(batch, decoded).map { i, photo in
                let r = request(i)
                guard let cut = self.infos[i].cut, case .crop(let origin, let size) = r.view else { return (photo, r.view, r.width, r.height) }
                let scale = SIMD2(Float(r.width), Float(r.height)) / size
                return (photo, .side(cut.side, focal: cut.focal * scale, center: (cut.center - origin) * scale, lens: lens(i) ?? cut.fisheye), r.width, r.height)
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
        let wanted = Set(photos.map { sources[$0] }).sorted(), missing = wanted.filter { kept[$0] == nil }, infos = infos
        nonisolated(unsafe) let device = processor.gpu.device
        let files = missing.filter { infos[$0].time == nil }
        var new = Dictionary(uniqueKeysWithValues: zip(files, try concurrentMap(files.count) { k in
            try autoreleasepool { try DecodedPhoto(infos[files[k]], device: device) }
        }))
        // Neighboring frames of a movie are quicker to read together.
        var runs: [[Int]] = []
        for i in missing where infos[i].time != nil {
            if let last = runs.last, last.count < 4, infos[last[0]].url == infos[i].url, infos[last[0]].track == infos[i].track { runs[runs.count - 1].append(i) } else { runs.append([i]) }
        }
        let groups = runs
        for (group, photos) in zip(groups, try concurrentMap(groups.count, { k in
            try autoreleasepool {
                try zip(groups[k], Movie.frames(infos[groups[k][0]].url, track: infos[groups[k][0]].track, groups[k].map { infos[$0].time! })).map { try DecodedPhoto($1, infos[$0], device: device) }
            }
        })) { for (i, photo) in zip(group, photos) { new[i] = photo } }
        let result = photos.map { kept[sources[$0]] ?? new[sources[$0]]! }
        for (i, photo) in new where used + photo.pixels.length <= room {
            kept[i] = photo
            used += photo.pixels.length
        }
        return result
    }
}
