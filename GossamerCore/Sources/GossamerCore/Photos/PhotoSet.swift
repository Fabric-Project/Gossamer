import Foundation
import Metal

/// The photos of one scene. Decodes a few at a time, and keeps decoded ones while there is room, because most are needed twice.
public final class PhotoSet
{
    public let infos: [PhotoInfo]
    let processor: ImageProcessor
    /// Bytes of decoded photos to keep.
    private let room: Int
    /// By the number of the first photo from the same file or frame, which `sources` tells for each
    private var kept: [Int: DecodedPhoto] = [:]
    private let sources: [Int]
    private var used = 0
    private var atOnce: Int { infos.contains { $0.cut != nil } ? 48 : 16 }

    public convenience init(_ infos: [PhotoInfo], device: MTLDevice) throws
    {
        try self.init(infos, processor: ImageProcessor(gpu: GPU(device: device)))
    }

    init(_ infos: [PhotoInfo], processor: ImageProcessor, room: Int = Int(ProcessInfo.processInfo.physicalMemory / 5))
    {
        self.infos = infos
        self.processor = processor
        self.room = room
        var first: [String: Int] = [:]
        sources = infos.enumerated().map { i, info in
            if let known = first[info.source]
            {
                return known
            }
            first[info.source] = i
            return i
        }
    }

    /// Photos that are in no file.
    init(_ infos: [PhotoInfo], decoded: [DecodedPhoto], processor: ImageProcessor)
    {
        self.infos = infos
        self.processor = processor
        room = 0
        sources = Array(infos.indices)
        kept = Dictionary(uniqueKeysWithValues: zip(infos.indices, decoded))
    }

    /// The photo's size with its longest side at most `limit`. Never larger than the photo. All parts of one photo shrink alike.
    func size(_ i: Int, longestSide limit: Int?) -> (width: Int, height: Int)
    {
        let w = infos[i].width
        let h = infos[i].height
        let longest = infos[i].cut?.largest ?? max(w, h)
        guard let limit, longest > limit else
        {
            return (w, h)
        }
        let scale = Double(limit) / Double(longest)
        return (max(1, Int((Double(w) * scale).rounded())), max(1, Int((Double(h) * scale).rounded())))
    }

    /// Calls `body` with a few finished images at a time, in order. `lens` tells the lens of fisheye photos, if it is known better than at first.
    func process(
        _ photos: [Int], lens: (Int) -> Fisheye? = { _ in nil }, _ request: (Int) -> (view: ImageProcessor.View, width: Int, height: Int),
        _ body: ([(photo: Int, image: PixelImage)]) throws -> Void
    ) throws
    {
        let atOnce = atOnce
        for start in stride(from: 0, to: photos.count, by: atOnce)
        {
            // Or finished GPU work would keep all pictures until the caller is done.
            try autoreleasepool {
                let batch = Array(photos[start..<min(start + atOnce, photos.count)])
                let decoded = try decode(batch)
                let images = try processor.process(
                    zip(batch, decoded).map { i, photo in
                        let r = request(i)
                        guard let cut = self.infos[i].cut, case .crop(let origin, let size) = r.view else
                        {
                            return (photo, r.view, r.width, r.height)
                        }
                        let scale = SIMD2(Float(r.width), Float(r.height)) / size
                        return (
                            photo,
                            .side(cut.side, focal: cut.focal * scale, center: (cut.center - origin) * scale, lens: lens(i) ?? cut.fisheye),
                            r.width, r.height
                        )
                    })
                try body(Array(zip(batch, images)))
            }
        }
    }

    /// Whole photos, resized.
    func resized(_ photos: [Int], longestSide limit: Int?, _ body: ([(photo: Int, image: PixelImage)]) throws -> Void) throws
    {
        try process(
            photos,
            { i in
                let size = self.size(i, longestSide: limit)
                return (.crop(origin: .zero, size: [Float(self.infos[i].width), Float(self.infos[i].height)]), size.width, size.height)
            }, body)
    }

    /// The same photos for another thread to work on, if all are in memory.
    func shared(on gpu: GPU) throws -> PhotoSet?
    {
        let decoded = sources.compactMap { kept[$0] }
        guard decoded.count == infos.count else
        {
            return nil
        }
        return PhotoSet(infos, decoded: decoded, processor: try ImageProcessor(gpu: gpu))
    }

    func forget()
    {
        kept = [:]
        used = 0
    }

    private func decode(_ photos: [Int]) throws -> [DecodedPhoto]
    {
        let missing = Set(photos.map { sources[$0] }).sorted().filter { kept[$0] == nil }
        var new = try decodeFiles(missing.filter { infos[$0].time == nil })
        new.merge(try decodeFrames(missing.filter { infos[$0].time != nil })) { $1 }
        let result = photos.map { kept[sources[$0]] ?? new[sources[$0]]! }
        for (i, photo) in new where used + photo.pixels.length <= room
        {
            kept[i] = photo
            used += photo.pixels.length
        }
        return result
    }

    private func decodeFiles(_ photos: [Int]) throws -> [Int: DecodedPhoto]
    {
        let infos = infos
        nonisolated(unsafe) let device = processor.gpu.device
        let decoded = try concurrentMap(photos.count) { k in
            try autoreleasepool { try DecodedPhoto(infos[photos[k]], device: device) }
        }
        return Dictionary(uniqueKeysWithValues: zip(photos, decoded))
    }

    /// Neighboring frames of a movie are quicker to read together.
    private func decodeFrames(_ photos: [Int]) throws -> [Int: DecodedPhoto]
    {
        let infos = infos
        nonisolated(unsafe) let device = processor.gpu.device
        var runs: [[Int]] = []
        for i in photos
        {
            if let last = runs.last, last.count < 4, infos[last[0]].url == infos[i].url, infos[last[0]].track == infos[i].track
            {
                runs[runs.count - 1].append(i)
            }
            else
            {
                runs.append([i])
            }
        }
        let groups = runs
        let decoded = try concurrentMap(groups.count) { k in
            try autoreleasepool {
                let first = infos[groups[k][0]]
                let frames = try Movie.frames(first.url, track: first.track, groups[k].map { infos[$0].time! })
                return try zip(groups[k], frames).map { try DecodedPhoto($1, infos[$0], device: device) }
            }
        }
        return Dictionary(uniqueKeysWithValues: zip(groups.joined(), decoded.joined()))
    }
}
