import AVFoundation
import CoreGraphics
import Foundation
import ImageIO

/// What a file says about how its picture shows directions. Nil if it says nothing, as most do.
enum Projection: Equatable {
    case flat, panorama
    /// One that Gossamer can't turn into flat pictures yet, such as cube maps, half panoramas and pictures for two eyes.
    case unknown

    static func read(photo url: URL) -> Projection? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil), let metadata = CGImageSourceCopyMetadataAtIndex(source, 0, nil) else { return nil }
        // Google's Photo Sphere tags, which all 360° cameras write
        var values: [String: String] = [:]
        CGImageMetadataEnumerateTagsUsingBlock(metadata, nil, nil) { _, tag in
            if CGImageMetadataTagCopyNamespace(tag) as String? == "http://ns.google.com/photos/1.0/panorama/", let name = CGImageMetadataTagCopyName(tag) as String? {
                values[name] = (CGImageMetadataTagCopyValue(tag) as? String)
            }
            return true
        }
        guard let name = values["ProjectionType"]?.lowercased() else { return nil }
        guard name == "equirectangular" else { return .unknown }
        // Panoramas from phones are only a part of one.
        func number(_ key: String) -> Double? { values[key].flatMap(Double.init) }
        for side in ["Width", "Height"] {
            if let whole = number("FullPano\(side)Pixels"), let part = number("CroppedAreaImage\(side)Pixels"), part < whole * 0.99 { return nil }
        }
        return .panorama
    }

    static func read(movie url: URL) -> Projection? { boxes(url) ?? system(url) }

    /// What macOS makes of the movie. It knows Apple's own labels.
    private static func system(_ url: URL) -> Projection? {
        nonisolated(unsafe) var found: (kind: String?, packing: String?) = (nil, nil)
        try? Movie.wait {
            guard let track = try await AVURLAsset(url: url).loadTracks(withMediaType: .video).first, let format = try await track.load(.formatDescriptions).first else { return }
            func value(_ key: CFString) -> String? { CMFormatDescriptionGetExtension(format, extensionKey: key) as? String }
            found = (value(kCMFormatDescriptionExtension_ProjectionKind), value(kCMFormatDescriptionExtension_ViewPackingKind))
        }
        guard let kind = found.kind else { return found.packing == nil ? nil : .unknown }
        guard found.packing == nil else { return .unknown }
        return kind == kCMFormatDescriptionProjectionKind_Rectilinear as String ? .flat : kind == kCMFormatDescriptionProjectionKind_Equirectangular as String ? .panorama : .unknown
    }

    // MARK: Google's Spherical Video, which macOS ignores

    /// Reads the movie's description, wherever in the file it is, without the frames.
    private static func boxes(_ url: URL) -> Projection? {
        guard let file = try? FileHandle(forReadingFrom: url), let end = try? file.seekToEnd() else { return nil }
        defer { try? file.close() }
        var at: UInt64 = 0
        while at + 8 <= end {
            guard (try? file.seek(toOffset: at)) != nil, let head = try? file.read(upToCount: 16), head.count >= 8, let box = Box([UInt8](head), 0, limit: end - at) else { return nil }
            if box.name == "moov" {
                guard box.size < 1 << 30, (try? file.seek(toOffset: at)) != nil, let bytes = try? file.read(upToCount: box.size) else { return nil }
                return parse([UInt8](bytes))
            }
            at += UInt64(box.size)
        }
        return nil
    }

    private struct Box {
        var name: String
        var start, size, header: Int
        /// Nil if there is no whole box at `at`. `limit` counts from `at`.
        init?(_ b: [UInt8], _ at: Int, limit: UInt64) {
            guard at + 8 <= b.count else { return nil }
            func number(_ from: Int, _ count: Int) -> UInt64 { (0..<count).reduce(0) { $0 << 8 | UInt64(b[from + $1]) } }
            var (size, header) = (number(at, 4), 8)
            if size == 1 {
                guard at + 16 <= b.count else { return nil }
                (size, header) = (number(at + 8, 8), 16)
            } else if size == 0 { size = limit }
            guard size >= UInt64(header), size <= limit else { return nil }
            (name, start, self.size, self.header) = (String(decoding: b[at + 4..<at + 8], as: UTF8.self), at, Int(size), header)
        }
        var inside: Range<Int> { start + header..<start + size }
    }

    /// `moov` is that whole box.
    static func parse(_ moov: [UInt8]) -> Projection? {
        func list(_ range: Range<Int>) -> [Box] {
            var result: [Box] = [], at = range.lowerBound
            while at < range.upperBound, let box = Box(moov, at, limit: UInt64(range.upperBound - at)) { result.append(box); at += box.size }
            return result
        }
        func find(_ path: [String], in range: Range<Int>) -> Box? {
            guard let box = list(range).first(where: { $0.name == path[0] }) else { return nil }
            return path.count == 1 ? box : find(Array(path.dropFirst()), in: box.inside)
        }
        guard let whole = Box(moov, 0, limit: UInt64(moov.count)) else { return nil }
        for track in list(whole.inside) where track.name == "trak" {
            // Version 2: boxes in the description of the frames, after 8 bytes that count those and 78 about the picture
            if let table = find(["mdia", "minf", "stbl", "stsd"], in: track.inside), table.inside.count > 8,
               let entry = list(table.inside.lowerBound + 8..<table.inside.upperBound).first, entry.inside.count > 78 {
                let own = entry.inside.lowerBound + 78..<entry.inside.upperBound
                if let projection = find(["sv3d", "proj"], in: own) {
                    if let eyes = find(["st3d"], in: own), eyes.inside.count >= 5, moov[eyes.inside.lowerBound + 4] != 0 { return .unknown }
                    guard let kind = list(projection.inside).first(where: { $0.name == "equi" }) else { return .unknown }
                    // How much is missing at each edge
                    return kind.inside.count >= 20 && moov[kind.inside.lowerBound + 4..<kind.inside.lowerBound + 20].contains { $0 != 0 } ? .unknown : .panorama
                }
            }
            // Version 1: XML
            let id: [UInt8] = [0xff, 0xcc, 0x82, 0x63, 0xf8, 0x55, 0x4a, 0x93, 0x88, 0x14, 0x58, 0x7a, 0x02, 0x52, 0x1f, 0xdd]
            for box in list(track.inside) where box.name == "uuid" && box.inside.count > 16 && Array(moov[box.inside.prefix(16)]) == id {
                let text = String(decoding: moov[box.inside.dropFirst(16)], as: UTF8.self).lowercased()
                func value(_ name: String) -> String? {
                    guard let from = text.range(of: "gspherical:\(name)>"), let to = text.range(of: "<", range: from.upperBound..<text.endIndex) else { return nil }
                    return text[from.upperBound..<to.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
                }
                guard value("spherical") == "true" else { continue }
                return value("projectiontype") ?? "equirectangular" == "equirectangular" && value("stereomode") ?? "mono" == "mono" ? .panorama : .unknown
            }
        }
        return nil
    }
}
