import Foundation
import Network

struct ShootManifest: Codable, Sendable
{
    let shoot: UUID
    let phone: UUID
    let name: String
    let movies: [ShootEntry]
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
        guard valid(code), !movies.isEmpty else { throw ShootError("Check the pairing code and recordings.") }
        ShootLog.note("Preparing \(movies.count) recordings")
        progress("Checking \(movies.count) recordings…")
        let entries = try movies.map(ShootEntry.init)
        try Task.checkCancellation()
        let channel = ShootChannel(NWConnection(to: endpoint, using: ShootChannel.parameters(code)), role: "Sender")
        defer { channel.close() }
        try await withTaskCancellationHandler {
            progress("Connecting…")
            try await channel.send(ShootManifest(shoot: shoot, phone: phone, name: name, movies: entries, sessionName: sessionName))
            for (movie, entry) in zip(movies, entries)
            {
                let offset = try await channel.receive(Int64.self)
                guard (0...entry.bytes).contains(offset) else { throw ShootError("Invalid resume offset.") }
                channel.log("Sending take \(entry.number), \(entry.bytes) bytes, offset \(offset)")
                let file = try FileHandle(forReadingFrom: movie.url)
                defer { try? file.close() }
                try file.seek(toOffset: UInt64(offset))
                var sent = offset
                var report = Reporter()
                while sent < entry.bytes
                {
                    guard let data = try file.read(upToCount: min(chunk, Int(entry.bytes - sent))), !data.isEmpty else
                    {
                        throw ShootError("Recording changed during transfer.")
                    }
                    try await channel.write(data)
                    sent += Int64(data.count)
                    report.update(entry, sent, progress)
                }
                guard try await channel.receive(UUID.self) == entry.take else { throw ShootError("Missing confirmation.") }
                channel.log("Mac confirmed take \(entry.number)")
            }
            // Let the receiver know the last receipt arrived before it closes the connection.
            try await channel.send(true)
        } onCancel: { channel.close() }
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
        try JSONEncoder().encode(manifest).write(to: index, options: .atomic)
        for entry in manifest.movies
        {
            try Task.checkCancellation()
            let store = try ShootStore(folder, manifest.phone, entry)
            channel.log("Receiving take \(entry.number), \(entry.bytes) bytes, offset \(store.offset)")
            try await channel.send(store.offset)
            var report = Reporter()
            while store.offset < entry.bytes
            {
                let data = try await channel.read(min(chunk, Int(entry.bytes - store.offset)))
                try store.append(data)
                report.update(entry, store.offset, progress)
            }
            try store.finish()
            channel.log("Verified take \(entry.number) by SHA-256")
            try await channel.send(entry.take)
        }
        _ = try await channel.receive(Bool.self)
        return folder
    }

    private struct Reporter
    {
        var last = Date.distantPast
        mutating func update(_ entry: ShootEntry, _ count: Int64, _ report: (String) -> Void)
        {
            guard Date().timeIntervalSince(last) > 0.25 || count == entry.bytes else { return }
            last = Date()
            report("Take \(entry.number) · \(Int(100 * Double(count) / Double(entry.bytes)))%")
        }
    }
}
