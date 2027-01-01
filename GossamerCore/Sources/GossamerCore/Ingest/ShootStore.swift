import CryptoKit
import Foundation

public struct ShootMovie: Sendable
{
    let take: UUID
    let number: Int
    public let url: URL

    public func matchesDigest(_ digest: Data) throws -> Bool
    {
        try ShootEntry.hash(url) == digest
    }

    public init(take: UUID, number: Int, url: URL)
    {
        self.take = take
        self.number = number
        self.url = url
    }
}

struct ShootError: LocalizedError
{
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

struct ShootEntry: Codable, Sendable
{
    let take: UUID
    let number: Int
    let bytes: Int64
    var digest: Data

    init(_ movie: ShootMovie) throws
    {
        try self.init(movie, streaming: false)
    }

    init(_ movie: ShootMovie, streaming: Bool) throws
    {
        take = movie.take
        number = movie.number
        bytes = Int64(try movie.url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0)
        digest = streaming ? Data() : try Self.hash(movie.url)
    }

    static func hash(_ url: URL) throws -> Data
    {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        var hash = SHA256()
        while let chunk = try file.piece(1 << 20)
        {
            try Task.checkCancellation()
            hash.update(data: chunk)
        }
        return Data(hash.finalize())
    }
}

/// One writer per phone. Only typed identifiers become path components.
final class ShootStore
{
    let destination: URL
    private let partial: URL
    private let entry: ShootEntry
    private var writer: FileHandle?
    private(set) var offset: Int64 = 0

    // Concurrent first arrivals must agree on one folder before writing any manifests.
    private static let allocation = Locked(())

    static func folder(in root: URL, shoot: UUID, name: String?) throws -> URL
    {
        try allocation.withLock { _ in
            let files = FileManager.default
            let legacy = root.appending(path: "Shoot \(shoot)")
            if files.fileExists(atPath: legacy.path)
            {
                try directory(legacy)
                return legacy
            }

            // A marker travels with the folder even if it is renamed in Finder.
            let marker = ".gossamer-\(shoot)"
            let keys: Set<URLResourceKey> = [.isDirectoryKey, .isSymbolicLinkKey]
            for child in try files.contentsOfDirectory(at: root, includingPropertiesForKeys: Array(keys))
            {
                guard let info = try? child.resourceValues(forKeys: keys), info.isDirectory == true,
                    info.isSymbolicLink == false else { continue }
                if files.fileExists(atPath: child.appending(path: marker).path) { return child }
            }

            let excluded = CharacterSet.controlCharacters.union(CharacterSet(charactersIn: "/:"))
            let title = (name ?? "").components(separatedBy: excluded).joined(separator: "-")
                .trimmingCharacters(in: .whitespacesAndNewlines.union(CharacterSet(charactersIn: ".")))
            guard !title.isEmpty, title.utf8.count <= 200,
                !(title.lowercased().hasPrefix("shoot ") && UUID(uuidString: String(title.dropFirst(6))) != nil)
            else
            {
                try directory(legacy)
                return legacy
            }

            var candidate = root.appending(path: title)
            var suffix = 2
            while files.fileExists(atPath: candidate.path)
            {
                candidate = root.appending(path: "\(title) \(suffix)")
                suffix += 1
            }
            try files.createDirectory(at: candidate, withIntermediateDirectories: false)
            try Data().write(to: candidate.appending(path: marker), options: .withoutOverwriting)
            return candidate
        }
    }

    static func directory(_ url: URL) throws
    {
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        try rejectLink(url)
    }

    private static func rejectLink(_ url: URL) throws
    {
        if (try? FileManager.default.destinationOfSymbolicLink(atPath: url.path)) != nil
        {
            throw ShootError("Choose a folder without symbolic links.")
        }
    }

    init(_ folder: URL, _ phone: UUID, _ entry: ShootEntry, streaming: Bool = false) throws
    {
        guard entry.number > 0, entry.bytes > 0, entry.digest.count == (streaming ? 0 : 32) else { throw ShootError("Invalid movie details.") }
        self.entry = entry
        let take = folder.appending(path: "Take \(entry.number) - \(entry.take)")
        try Self.directory(take)
        destination = take.appending(path: "\(phone).mov")
        partial = take.appending(path: ".\(phone).partial")
        try Self.rejectLink(destination)
        try Self.rejectLink(partial)
        if FileManager.default.fileExists(atPath: destination.path)
        {
            let size = try destination.resourceValues(forKeys: [.fileSizeKey]).fileSize
            guard size == Int(exactly: entry.bytes) else { throw ShootError("A different recording already exists.") }
            if !streaming { try verifyExisting(entry.digest) }
            offset = entry.bytes
            return
        }
        if !FileManager.default.fileExists(atPath: partial.path)
        {
            try Data().write(to: partial, options: .withoutOverwriting)
        }
        let file = try FileHandle(forWritingTo: partial)
        writer = file
        offset = Int64(try file.seekToEnd())
        if offset > entry.bytes
        {
            try file.truncate(atOffset: 0)
            offset = 0
        }
    }

    func append(_ data: Data) throws
    {
        guard let writer, data.count <= entry.bytes - offset else { throw ShootError("Unexpected movie bytes.") }
        try writer.write(contentsOf: data)
        offset += Int64(data.count)
    }

    private func verifyExisting(_ digest: Data) throws
    {
        guard try ShootEntry.hash(destination) == digest else { throw ShootError("A different recording already exists.") }
    }

    func finish(trailer: Data? = nil) throws
    {
        let digest = trailer ?? entry.digest
        guard digest.count == 32, entry.digest.isEmpty == (trailer != nil) else { throw ShootError("Invalid checksum.") }
        guard let writer else
        {
            if let trailer { try verifyExisting(trailer) }
            return
        }
        try writer.close()
        self.writer = nil
        guard offset == entry.bytes, try ShootEntry.hash(partial) == digest else
        {
            try FileManager.default.removeItem(at: partial)
            throw ShootError("Checksum mismatch. Send the shoot again.")
        }
        try FileManager.default.moveItem(at: partial, to: destination)
    }
}
