import AVFoundation
import Foundation
import ImageIO

extension PhotoInfo
{
    /// What the file says about how it was taken. Leaves out where, and all that it doesn't tell.
    public func details() async -> [PhotoDetail]
    {
        var result: [PhotoDetail] = []
        func add(_ name: String, _ value: String?)
        {
            if let value, !value.isEmpty
            {
                result.append(PhotoDetail(name: name, value: value))
            }
        }
        func size(_ w: Int, _ h: Int) -> String
        {
            "\(w) × \(h)"
        }
        if let cut
        {
            add("Lens type", cut.fisheye == nil ? "360°" : "Fisheye")
            add("Part", "\(cut.side.name.capitalized), \(size(width, height))")
        }
        add("Size", size(lens.width, lens.height))
        if time == nil
        {
            add("Format", Self.type(url))
            photoDetails(add)
        }
        else
        {
            await movieDetails(add)
        }
        return result
    }

    private static func type(_ url: URL) -> String?
    {
        (try? url.resourceValues(forKeys: [.localizedTypeDescriptionKey]))?.localizedTypeDescription
    }
    private static func millimeters(_ v: Double) -> String
    {
        "\(v.formatted(.number.precision(.fractionLength(0...1)))) mm"
    }

    private func photoDetails(_ add: (String, String?) -> Void)
    {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
            let info = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
        else
        {
            return
        }
        let exif = info[kCGImagePropertyExifDictionary] as? [CFString: Any] ?? [:]
        let tiff = info[kCGImagePropertyTIFFDictionary] as? [CFString: Any] ?? [:]
        func number(_ key: CFString) -> Double?
        {
            (exif[key] as? NSNumber)?.doubleValue
        }
        add("Camera", tiff[kCGImagePropertyTIFFModel] as? String)
        add("Lens", exif[kCGImagePropertyExifLensModel] as? String)
        add("Focal length", number(kCGImagePropertyExifFocalLength).map(Self.millimeters))
        add("In 35 mm terms", number(kCGImagePropertyExifFocalLenIn35mmFilm).map(Self.millimeters))
        add("Aperture", number(kCGImagePropertyExifFNumber).map { "f/\($0.formatted(.number.precision(.fractionLength(0...1))))" })
        add(
            "Shutter",
            number(kCGImagePropertyExifExposureTime).flatMap {
                $0 <= 0 ? nil : $0 < 0.4 ? "1/\(Int((1 / $0).rounded())) s" : "\($0.formatted(.number.precision(.fractionLength(0...1)))) s"
            })
        add("ISO", (exif[kCGImagePropertyExifISOSpeedRatings] as? [NSNumber])?.first.map { "\($0.intValue)" })
        // Written as 2026:01:13 09:29:36, in the camera's own time
        add(
            "Taken",
            (exif[kCGImagePropertyExifDateTimeOriginal] as? String).map { text in
                let parts = text.split(separator: " ")
                return parts.count == 2 ? "\(parts[0].replacingOccurrences(of: ":", with: "-")) \(parts[1].prefix(5))" : text
            })
        add("Color", info[kCGImagePropertyProfileName] as? String)
    }

    private func movieDetails(_ add: (String, String?) -> Void) async
    {
        let asset = AVURLAsset(url: url)
        guard let track = try? await asset.loadTracks(withMediaType: .video).first else
        {
            return
        }
        if let format = try? await track.load(.formatDescriptions).first
        {
            let code = CMFormatDescriptionGetMediaSubType(format)
            let known = CMFormatDescriptionGetExtension(format, extensionKey: kCMFormatDescriptionExtension_FormatName) as? String
            add("Format", known ?? String(decoding: [24, 16, 8, 0].map { UInt8(code >> $0 & 255) }, as: UTF8.self))
            let curve = CMFormatDescriptionGetExtension(format, extensionKey: kCMFormatDescriptionExtension_TransferFunction) as? String
            if let curve
            {
                add(
                    "Range",
                    curve == kCMFormatDescriptionTransferFunction_ITU_R_2100_HLG as String
                        ? "HDR (HLG)" : curve == kCMFormatDescriptionTransferFunction_SMPTE_ST_2084_PQ as String ? "HDR (PQ)" : "SDR")
            }
        }
        add(
            "Frame rate",
            (try? await track.load(.nominalFrameRate)).map {
                "\(Double($0).formatted(.number.precision(.fractionLength(0...2)))) per second"
            })
        add("Bit rate", (try? await track.load(.estimatedDataRate)).map { "\(Int((Double($0) / 1e6).rounded())) Mbit/s" })
        add("Length", (try? await asset.load(.duration)).map { Duration.seconds($0.seconds).formatted(.time(pattern: .minuteSecond)) })
        let tags = (try? await Movie.tags(asset)) ?? .init()
        add("Camera", tags.names["model"] ?? tags.names["make"])
        add("Lens", tags.names["lens_model"])
        add("In 35 mm terms", tags.focal35 > 0 ? Self.millimeters(tags.focal35) : nil)
        if let date = try? await asset.load(.creationDate)?.load(.dateValue)
        {
            add("Taken", date.formatted(date: .abbreviated, time: .shortened))
        }
    }
}
