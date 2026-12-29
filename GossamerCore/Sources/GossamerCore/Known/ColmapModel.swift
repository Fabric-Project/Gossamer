import Foundation
import simd

/// All of what COLMAP writes about a solve that matters here, from its binary or its text files
struct ColmapModel
{
    var lenses: [UInt32: KnownLens] = [:]
    /// Sorted by name
    var images: [Image] = []
    var points: [UInt64: KnownCameras.Point] = [:]

    init(_ folder: URL) throws
    {
        if FileManager.default.fileExists(atPath: folder.appending(path: "images.bin").path)
        {
            try readBinary(folder)
        }
        else
        {
            try readText(folder)
        }
        images.sort { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    /// Whether a folder holds a solve
    static func isPresent(in folder: URL) -> Bool
    {
        ["bin", "txt"].contains { type in
            ["cameras", "images"].allSatisfy { FileManager.default.fileExists(atPath: folder.appending(path: "\($0).\(type)").path) }
        }
    }

    /// How many photos a solve placed, without reading all of it if there is a quicker way
    static func imageCount(in folder: URL) -> Int
    {
        if var reader = try? BinaryReader(folder.appending(path: "images.bin"))
        {
            return Int(clamping: (try? reader.read(UInt64.self)) ?? 0)
        }
        return (try? ColmapModel(folder).images.count) ?? 0
    }

    // MARK: Binary

    private mutating func readBinary(_ folder: URL) throws
    {
        var reader = try BinaryReader(folder.appending(path: "cameras.bin"))
        for _ in 0..<(try reader.read(UInt64.self))
        {
            let id = try reader.read(UInt32.self)
            let number = try reader.read(Int32.self)
            let model = try ColmapLensModel.known(number)
            let width = try reader.read(UInt64.self)
            let height = try reader.read(UInt64.self)
            let values = try (0..<model.valueCount).map { _ in try reader.read(Double.self) }
            lenses[id] = model.lens(width: Int(clamping: width), height: Int(clamping: height), values)
        }
        reader = try BinaryReader(folder.appending(path: "images.bin"))
        for _ in 0..<(try reader.read(UInt64.self))
        {
            images.append(try Self.readImage(&reader))
        }
        let file = folder.appending(path: "points3D.bin")
        guard FileManager.default.fileExists(atPath: file.path) else
        {
            return
        }
        reader = try BinaryReader(file)
        for _ in 0..<(try reader.read(UInt64.self))
        {
            let id = try reader.read(UInt64.self)
            let position = try Self.readVector(&reader)
            let color = SIMD3(try reader.read(UInt8.self), try reader.read(UInt8.self), try reader.read(UInt8.self))
            try reader.skip(8) // Error
            try reader.skip(8 * Int(clamping: try reader.read(UInt64.self)))
            points[id] = KnownCameras.Point(position: position, color: color)
        }
    }

    private static func readImage(_ reader: inout BinaryReader) throws -> Image
    {
        try reader.skip(4) // Number of the photo
        let turn = simd_quatd(real: try reader.read(Double.self), imag: try readVector(&reader))
        let translation = try readVector(&reader)
        let lensID = try reader.read(UInt32.self)
        var image = Image(name: try reader.readString(), lensID: lensID, turn: turn, translation: translation)
        for _ in 0..<(try reader.read(UInt64.self))
        {
            let position = SIMD2(try reader.read(Double.self), try reader.read(Double.self))
            let point = try reader.read(UInt64.self)
            image.add(position, point)
        }
        return image
    }

    private static func readVector(_ reader: inout BinaryReader) throws -> SIMD3<Double>
    {
        SIMD3(try reader.read(Double.self), try reader.read(Double.self), try reader.read(Double.self))
    }

    // MARK: Text

    private mutating func readText(_ folder: URL) throws
    {
        for line in try Self.lines(folder, "cameras.txt")
        {
            let words = line.split(separator: " ")
            guard words.count > 4, let id = UInt32(words[0]), let width = Int(words[2]), let height = Int(words[3]) else
            {
                throw Self.damaged(folder, "cameras.txt")
            }
            let model = try ColmapLensModel.named(String(words[1]))
            let values = words[4...].compactMap { Double($0) }
            guard values.count == model.valueCount else
            {
                throw Self.damaged(folder, "cameras.txt")
            }
            lenses[id] = model.lens(width: width, height: height, values)
        }
        // Two lines each, of which the second is empty if nothing was seen
        let lines = try Self.lines(folder, "images.txt", keepsEmpty: true)
        for index in stride(from: 0, to: lines.count, by: 2)
        {
            let words = lines[index].split(separator: " ", maxSplits: 9)
            let values = words.dropFirst().prefix(7).compactMap { Double($0) }
            guard words.count == 10, values.count == 7, let lensID = UInt32(words[8]) else
            {
                throw Self.damaged(folder, "images.txt")
            }
            var image = Image(
                name: String(words[9]), lensID: lensID, turn: simd_quatd(ix: values[1], iy: values[2], iz: values[3], r: values[0]),
                translation: SIMD3(values[4], values[5], values[6]))
            let seen = lines.indices.contains(index + 1) ? lines[index + 1].split(separator: " ") : []
            for place in stride(from: 0, to: seen.count - 2, by: 3)
            {
                if let x = Double(seen[place]), let y = Double(seen[place + 1]), let point = UInt64(seen[place + 2])
                {
                    image.add(SIMD2(x, y), point)
                }
            }
            images.append(image)
        }
        for line in (try? Self.lines(folder, "points3D.txt")) ?? []
        {
            let words = line.split(separator: " ", maxSplits: 8)
            let values = words.dropFirst().prefix(6).compactMap { Double($0) }
            if let id = words.first.flatMap({ UInt64($0) }), values.count == 6
            {
                points[id] = KnownCameras.Point(
                    position: SIMD3(values[0], values[1], values[2]), color: SIMD3(values[3...].map { UInt8(min(max($0, 0), 255)) }))
            }
        }
    }

    /// Without comments
    private static func lines(_ folder: URL, _ name: String, keepsEmpty: Bool = false) throws -> [Substring]
    {
        let text = try String(contentsOf: folder.appending(path: name), encoding: .utf8)
        var lines = text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).filter { !$0.hasPrefix("#") }
        if text.last?.isNewline == true
        {
            lines.removeLast()
        }
        return keepsEmpty ? lines : lines.filter { !$0.isEmpty }
    }

    private static func damaged(_ folder: URL, _ file: String) -> GossamerError
    {
        .scene("\(folder.lastPathComponent)/\(file) can't be read")
    }
}
