import AVFoundation
import CoreGraphics
import Foundation
import ImageIO

/// What a file says about how its picture shows directions. Nil if it says nothing, as most do.
enum Projection: Equatable
{
    case flat, panorama
    /// One that Gossamer can't turn into flat pictures yet, such as cube maps, half panoramas and pictures for two eyes.
    case unknown

    static func read(photo url: URL) -> Projection?
    {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil), let metadata = CGImageSourceCopyMetadataAtIndex(source, 0, nil)
        else
        {
            return nil
        }
        // Google's Photo Sphere tags, which all 360° cameras write
        var values: [String: String] = [:]
        CGImageMetadataEnumerateTagsUsingBlock(metadata, nil, nil) { _, tag in
            if CGImageMetadataTagCopyNamespace(tag) as String? == "http://ns.google.com/photos/1.0/panorama/",
                let name = CGImageMetadataTagCopyName(tag) as String?
            {
                values[name] = (CGImageMetadataTagCopyValue(tag) as? String)
            }
            return true
        }
        guard let name = values["ProjectionType"]?.lowercased() else
        {
            return nil
        }
        guard name == "equirectangular" else
        {
            return .unknown
        }
        // Panoramas from phones are only a part of one.
        func number(_ key: String) -> Double?
        {
            values[key].flatMap(Double.init)
        }
        for side in ["Width", "Height"]
        {
            if let whole = number("FullPano\(side)Pixels"), let part = number("CroppedAreaImage\(side)Pixels"), part < whole * 0.99
            {
                return nil
            }
        }
        return .panorama
    }

    static func read(movie url: URL) -> Projection?
    {
        boxes(url) ?? system(url)
    }

    /// What macOS makes of the movie. It knows Apple's own labels.
    private static func system(_ url: URL) -> Projection?
    {
        guard #available(iOS 18, *) else
        {
            return nil
        }
        nonisolated(unsafe) var found: (kind: String?, packing: String?) = (nil, nil)
        try? Movie.wait {
            guard let track = try await AVURLAsset(url: url).loadTracks(withMediaType: .video).first,
                let format = try await track.load(.formatDescriptions).first
            else
            {
                return
            }
            func value(_ key: CFString) -> String?
            {
                CMFormatDescriptionGetExtension(format, extensionKey: key) as? String
            }
            found = (value(kCMFormatDescriptionExtension_ProjectionKind), value(kCMFormatDescriptionExtension_ViewPackingKind))
        }
        guard let kind = found.kind else
        {
            return found.packing == nil ? nil : .unknown
        }
        guard found.packing == nil else
        {
            return .unknown
        }
        return kind == kCMFormatDescriptionProjectionKind_Rectilinear as String
            ? .flat : kind == kCMFormatDescriptionProjectionKind_Equirectangular as String ? .panorama : .unknown
    }

    // MARK: Google's Spherical Video, which macOS ignores

    /// Reads the movie's description, wherever in the file it is, without the frames.
    private static func boxes(_ url: URL) -> Projection?
    {
        guard let file = try? FileHandle(forReadingFrom: url), let end = try? file.seekToEnd() else
        {
            return nil
        }
        defer { try? file.close() }
        var at: UInt64 = 0
        while at + 8 <= end
        {
            guard (try? file.seek(toOffset: at)) != nil, let head = try? file.read(upToCount: 16), head.count >= 8,
                let box = Box([UInt8](head), 0, limit: end - at)
            else
            {
                return nil
            }
            if box.name == "moov"
            {
                guard box.size < 1 << 30, (try? file.seek(toOffset: at)) != nil, let bytes = try? file.read(upToCount: box.size) else
                {
                    return nil
                }
                return parse([UInt8](bytes))
            }
            at += UInt64(box.size)
        }
        return nil
    }

    /// `moov` is that whole box.
    static func parse(_ moov: [UInt8]) -> Projection?
    {
        guard let whole = Box(moov, 0, limit: UInt64(moov.count)) else
        {
            return nil
        }
        let boxes = BoxReader(bytes: moov)
        for track in boxes.list(whole.inside) where track.name == "trak"
        {
            if let projection = version2(track, boxes) ?? version1(track, boxes)
            {
                return projection
            }
        }
        return nil
    }

    /// Boxes in the description of the frames, after 8 bytes that count those and 78 about the picture
    private static func version2(_ track: Box, _ boxes: BoxReader) -> Projection?
    {
        guard let table = boxes.find(["mdia", "minf", "stbl", "stsd"], in: track.inside), table.inside.count > 8,
            let entry = boxes.list(table.inside.lowerBound + 8..<table.inside.upperBound).first, entry.inside.count > 78
        else
        {
            return nil
        }
        let own = entry.inside.lowerBound + 78..<entry.inside.upperBound
        guard let projection = boxes.find(["sv3d", "proj"], in: own) else
        {
            return nil
        }
        if let eyes = boxes.find(["st3d"], in: own), eyes.inside.count >= 5, boxes.bytes[eyes.inside.lowerBound + 4] != 0
        {
            return .unknown
        }
        guard let kind = boxes.find(["equi"], in: projection.inside) else
        {
            return .unknown
        }
        // How much is missing at each edge
        let edges = kind.inside.dropFirst(4).prefix(16)
        return edges.count == 16 && boxes.bytes[edges].contains { $0 != 0 } ? .unknown : .panorama
    }

    /// XML in a box with a known number
    private static func version1(_ track: Box, _ boxes: BoxReader) -> Projection?
    {
        let id: [UInt8] = [0xff, 0xcc, 0x82, 0x63, 0xf8, 0x55, 0x4a, 0x93, 0x88, 0x14, 0x58, 0x7a, 0x02, 0x52, 0x1f, 0xdd]
        for box in boxes.list(track.inside) where box.name == "uuid" && box.inside.count > 16
        {
            guard Array(boxes.bytes[box.inside.prefix(16)]) == id else
            {
                continue
            }
            let text = String(decoding: boxes.bytes[box.inside.dropFirst(16)], as: UTF8.self).lowercased()
            guard value("spherical", in: text) == "true" else
            {
                continue
            }
            let isWhole = value("projectiontype", in: text) ?? "equirectangular" == "equirectangular"
            let isMono = value("stereomode", in: text) ?? "mono" == "mono"
            return isWhole && isMono ? .panorama : .unknown
        }
        return nil
    }

    private static func value(_ name: String, in text: String) -> String?
    {
        guard let from = text.range(of: "gspherical:\(name)>"), let to = text.range(of: "<", range: from.upperBound..<text.endIndex) else
        {
            return nil
        }
        return text[from.upperBound..<to.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
