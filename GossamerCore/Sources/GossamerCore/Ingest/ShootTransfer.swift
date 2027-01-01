import CryptoKit
import Foundation
import Network

struct ShootManifest: Codable, Sendable
{
    let shoot: UUID
    let phone: UUID
    let name: String
    var movies: [ShootEntry]
    var trailingDigests: Bool? = nil
    // Older senders expect a nonnegative resume offset immediately.
    var canQueue: Bool? = nil
    var pairing: UUID? = nil
    var sessionName: String? = nil
}

public enum ShootTransfer
{
    public static let service = "_goss-ingest._tcp"
    private static let alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    private static let chunk = 1 << 20

    public static func newCode() -> String
    {
        var random = SystemRandomNumberGenerator()
        return String((0..<16).compactMap { _ in alphabet.randomElement(using: &random) })
    }

    public static func valid(_ code: String) -> Bool
    {
        code.count == 16 && code.allSatisfy { alphabet.contains($0) }
    }

    private static let qrPrefix = "gossamer-ingest:v1:"

    public static func qrPayload(_ code: String) -> String { qrPrefix + code }

    public static func scannedCode(_ payload: String) -> String?
    {
        guard payload.hasPrefix(qrPrefix) else { return nil }
        let code = String(payload.dropFirst(qrPrefix.count))
        return valid(code) ? code : nil
    }

    public static func pair(to endpoint: NWEndpoint, code: String) async throws
    {
        guard valid(code) else { throw ShootError("Check the pairing code.") }
        let channel = ShootChannel(NWConnection(to: endpoint, using: ShootChannel.parameters(code)), role: "Pairing")
        defer { channel.close() }
        try await withTaskCancellationHandler {
            let challenge = UUID()
            try await channel.send(ShootManifest(shoot: UUID(), phone: UUID(), name: "", movies: [], pairing: challenge))
            guard try await channel.receive(UUID.self) == challenge else { throw ShootError("Pairing failed.") }
            try await channel.send(true)
        } onCancel: { channel.close() }
    }

    public static func send(
        _ movies: [ShootMovie], shoot: UUID, phone: UUID, name: String, sessionName: String? = nil, to endpoint: NWEndpoint, code: String,
        progress: @escaping @Sendable (String) -> Void
    ) async throws
    {
        _ = try await sendVerified(movies, shoot: shoot, phone: phone, name: name, sessionName: sessionName,
            to: endpoint, code: code, progress: progress)
    }

    /// Return the exact digests acknowledged by the receiver only after every movie succeeded.
    public static func sendVerified(
        _ movies: [ShootMovie], shoot: UUID, phone: UUID, name: String, sessionName: String? = nil, to endpoint: NWEndpoint, code: String,
        streaming: Bool = false, progress: @escaping @Sendable (String) -> Void
    ) async throws -> [UUID: Data]
    {
        guard valid(code), !movies.isEmpty else { throw ShootError("Check the pairing code and recordings.") }
        ShootLog.note("Preparing \(movies.count) recordings")
        if !streaming { progress("Checking \(movies.count) recordings…") }
        let entries = try movies.map { try ShootEntry($0, streaming: streaming) }
        var receipts: [UUID: Data] = [:]
        try Task.checkCancellation()
        let channel = ShootChannel(NWConnection(to: endpoint, using: ShootChannel.parameters(code)), role: "Sender")
        defer { channel.close() }
        try await withTaskCancellationHandler {
            progress("Connecting…")
            try await channel.send(ShootManifest(shoot: shoot, phone: phone, name: name, movies: entries, trailingDigests: streaming ? true : nil, canQueue: true, sessionName: sessionName))
            for (movie, entry) in zip(movies, entries)
            {
                var offset = try await channel.receive(Int64.self)
                if offset == -1
                {
                    progress("Waiting for a transfer slot…")
                    repeat { offset = try await channel.receive(Int64.self) } while offset == -1
                }
                guard (0...entry.bytes).contains(offset) else { throw ShootError("Invalid resume offset.") }
                channel.log("Sending take \(entry.number), \(entry.bytes) bytes, offset \(offset)")
                let file = try FileHandle(forReadingFrom: movie.url)
                defer { try? file.close() }
                var hash = SHA256()
                if !streaming { try file.seek(toOffset: UInt64(offset)) }
                var position = streaming ? 0 : offset
                // A resumed prefix still contributes to the full digest. Only the suffix crosses Wi-Fi.
                while position < offset
                {
                    try Task.checkCancellation()
                    let prefix = try piece(file, remaining: offset - position)
                    hash.update(data: prefix)
                    position += Int64(prefix.count)
                }
                var report = Reporter(offset: offset)
                var next = position < entry.bytes ? try piece(file, remaining: entry.bytes - position) : nil
                while let data = next
                {
                    // One outstanding send and one read ahead. Await before enqueueing the next chunk.
                    async let written: Void = channel.write(data)
                    if streaming { hash.update(data: data) }
                    position += Int64(data.count)
                    next = position < entry.bytes ? try piece(file, remaining: entry.bytes - position) : nil
                    try await written
                    report.update(entry, position, progress)
                }
                let digest = streaming ? Data(hash.finalize()) : entry.digest
                if streaming { try await channel.write(digest) }
                guard try await channel.receive(UUID.self) == entry.take else { throw ShootError("Missing confirmation.") }
                receipts[entry.take] = digest
                channel.log("Mac confirmed take \(entry.number)")
            }
            // Let the receiver know the last receipt arrived before it closes the connection.
            try await channel.send(true)
        } onCancel: { channel.close() }
        return receipts
    }

    private static func piece(_ file: FileHandle, remaining: Int64) throws -> Data
    {
        guard let data = try file.piece(Int(min(Int64(chunk), remaining))), !data.isEmpty else
        {
            throw ShootError("Recording changed during transfer.")
        }
        return data
    }

    static func receive(
        _ manifest: ShootManifest, into root: URL, over channel: ShootChannel,
        progress: @escaping @Sendable (String) -> Void
    ) async throws -> URL
    {
        guard !manifest.movies.isEmpty, manifest.name.utf8.count <= 512,
            Set(manifest.movies.map(\.take)).count == manifest.movies.count else { throw ShootError("Invalid shoot manifest.") }
        let folder = try ShootStore.folder(in: root, shoot: manifest.shoot, name: manifest.sessionName)
        let index = folder.appending(path: "\(manifest.phone).json")
        var verified = manifest
        let streaming = manifest.trailingDigests == true
        for (position, entry) in manifest.movies.enumerated()
        {
            try Task.checkCancellation()
            let store = try ShootStore(folder, manifest.phone, entry, streaming: streaming)
            channel.log("Receiving take \(entry.number), \(entry.bytes) bytes, offset \(store.offset)")
            try await channel.send(store.offset)
            var report = Reporter(offset: store.offset)
            while store.offset < entry.bytes
            {
                let data = try await channel.read(min(chunk, Int(entry.bytes - store.offset)))
                try store.append(data)
                report.update(entry, store.offset, progress)
            }
            let trailer = streaming ? try await channel.read(32) : nil
            try store.finish(trailer: trailer)
            if let trailer { verified.movies[position].digest = trailer }
            if position == manifest.movies.count - 1
            {
                verified.trailingDigests = nil
                try JSONEncoder().encode(verified).write(to: index, options: .atomic)
            }
            channel.log("Verified take \(entry.number) by SHA-256")
            try await channel.send(entry.take)
        }
        _ = try await channel.receive(Bool.self)
        return folder
    }

    private struct Reporter
    {
        let offset: Int64
        let start = ContinuousClock.now
        var last: ContinuousClock.Instant?

        mutating func update(_ entry: ShootEntry, _ count: Int64, _ report: (String) -> Void)
        {
            let now = ContinuousClock.now
            if let last, now - last < .milliseconds(250), count != entry.bytes { return }
            last = now
            let elapsed = (now - start).components
            let seconds = Double(elapsed.seconds) + Double(elapsed.attoseconds) / 1e18
            var message = "Take \(entry.number) · \(Int(100 * Double(count) / Double(entry.bytes)))%"
            if seconds >= 0.25
            {
                let speed = Double(count - offset) / seconds / 1_000_000
                message += " · " + speed.formatted(.number.precision(.fractionLength(1))) + " MB/s"
            }
            report(message)
        }
    }
}
