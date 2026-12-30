import CryptoKit
import Foundation

public struct ShootMovie: Sendable
{
    let take: UUID
    let number: Int
    public let url: URL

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
    let digest: Data

    init(_ movie: ShootMovie) throws
    {
        take = movie.take
        number = movie.number
        bytes = Int64(try movie.url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0)
        digest = try Self.hash(movie.url)
    }

    static func hash(_ url: URL) throws -> Data
    {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        var hash = SHA256()
        while let chunk = try file.read(upToCount: 1 << 20), !chunk.isEmpty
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

    init(_ folder: URL, _ phone: UUID, _ entry: ShootEntry) throws
    {
        guard entry.number > 0, entry.bytes > 0, entry.digest.count == 32 else { throw ShootError("Invalid movie details.") }
        self.entry = entry
        let take = folder.appending(path: "Take \(entry.number) - \(entry.take)")
        try Self.directory(take)
        destination = take.appending(path: "\(phone).mov")
        partial = take.appending(path: ".\(phone).partial")
        try Self.rejectLink(destination)
        try Self.rejectLink(partial)
        if FileManager.default.fileExists(atPath: destination.path)
        {
            guard try ShootEntry.hash(destination) == entry.digest else { throw ShootError("A different recording already exists.") }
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

    func finish() throws
    {
        guard let writer else { return }
        try writer.close()
        self.writer = nil
        guard offset == entry.bytes, try ShootEntry.hash(partial) == entry.digest else
        {
            try FileManager.default.removeItem(at: partial)
            throw ShootError("Checksum mismatch. Send the shoot again.")
        }
        try FileManager.default.moveItem(at: partial, to: destination)
    }
}
