import Foundation
import Network
import Testing
@testable import GossamerCore

struct ShootTransferTests
{
    @Test func refusedAlternatePathIsNotARecordingFailure()
    {
        let refusal = NWError.posix(.ECONNREFUSED)
        #expect(!ShootReceiver.shouldReport(refusal, hasManifest: false))
        #expect(ShootReceiver.shouldReport(refusal, hasManifest: true))
        #expect(ShootReceiver.shouldReport(NWError.posix(.ECONNRESET), hasManifest: true))
        #expect(ShootReceiver.shouldReport(NWError.tls(-9846), hasManifest: false))
        #expect(ShootReceiver.shouldReport(ShootError("Bad manifest"), hasManifest: false))
    }

    @Test func resumeAndVerify() throws
    {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appending(path: "original.mov")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let bytes = Data(repeating: 23, count: 1_200_000)
        try bytes.write(to: source)
        let item = ShootMovie(take: UUID(), number: 1, url: source)
        let entry = try ShootEntry(item)
        let folder = root.appending(path: "shoot")
        let phone = UUID()
        let file = try ShootStore(folder, phone, entry)
        try file.append(bytes.prefix(120))
        let retry = try ShootStore(folder, phone, entry)
        #expect(retry.offset == 120)
        try retry.append(bytes.dropFirst(120))
        try retry.finish()
        #expect(try Data(contentsOf: retry.destination) == bytes)
        #expect(try ShootStore(folder, phone, entry).offset == bytes.count)
        let conflictingSource = root.appending(path: "different.mov")
        try Data([1, 2, 3]).write(to: conflictingSource)
        let conflict = try ShootEntry(ShootMovie(take: entry.take, number: 1, url: conflictingSource))
        #expect(throws: (any Error).self) { try ShootStore(folder, phone, conflict) }
        #expect(try Data(contentsOf: retry.destination) == bytes)
        let bad = try ShootStore(folder, UUID(), entry)
        try bad.append(Data(repeating: 0, count: bytes.count))
        #expect(throws: (any Error).self) { try bad.finish() }
        #expect(!FileManager.default.fileExists(atPath: bad.destination.path))
        #expect(try Data(contentsOf: source) == bytes)
    }
}

extension ShootTransferTests
{
    @MainActor @Test func authenticatedLoopback() async throws
    {
        let root = URL.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        var verifiedFolders: [URL] = []
        let receiver = try ShootReceiver(folder: root, advertise: false, verified: { verifiedFolders.append($0) }) { _, _ in }
        defer { receiver.stop() }
        for _ in 0..<100 where receiver.port == nil { try await Task.sleep(for: .milliseconds(20)) }
        let endpoint = NWEndpoint.hostPort(host: "127.0.0.1", port: try #require(receiver.port))
        #expect(ShootTransfer.scannedCode(ShootTransfer.qrPayload(receiver.code)) == receiver.code)
        #expect(ShootTransfer.scannedCode(receiver.code) == nil)
        #expect(ShootTransfer.scannedCode(ShootTransfer.qrPayload("bad")) == nil)
        do { try await ShootTransfer.pair(to: endpoint, code: ShootTransfer.newCode()); Issue.record("Wrong key paired") } catch {}
        try await ShootTransfer.pair(to: endpoint, code: receiver.code)
        #expect(verifiedFolders.isEmpty)
        #expect(try FileManager.default.contentsOfDirectory(atPath: root.path).isEmpty)
        let source = root.appending(path: "source.mov")
        let bytes = Data(repeating: 31, count: 2_100_001)
        try bytes.write(to: source)
        let movie = ShootMovie(take: UUID(), number: 2, url: source)
        let shoot = UUID(), phone = UUID()
        func send(_ code: String) async throws
        {
            try await ShootTransfer.send([movie], shoot: shoot, phone: phone, name: "Camera", to: endpoint, code: code) { _ in }
        }
        for _ in 0..<3
        {
            do { try await send(ShootTransfer.newCode()); Issue.record("Accepted a different key") } catch {}
        }
        let folder = root.appending(path: "Shoot \(shoot)")
        try ShootStore.directory(folder)
        let partial = try ShootStore(folder, phone, ShootEntry(movie))
        try partial.append(bytes.prefix(57_001))
        #expect(verifiedFolders.isEmpty)
        for count in 1...2
        {
            try await send(receiver.code)
            for _ in 0..<100 where verifiedFolders.count < count { try await Task.sleep(for: .milliseconds(10)) }
            #expect(verifiedFolders.map(\.path) == Array(repeating: folder.path, count: count))
        }
        let files = try #require(FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil))
        let received = files.compactMap { $0 as? URL }.filter { $0.lastPathComponent == "\(phone).mov" }
        #expect(received.count == 1)
        #expect(try Data(contentsOf: #require(received.first)) == bytes)
    }
}

extension ShootTransferTests
{
    @Test func namedFoldersKeepShootIdentity() throws
    {
        let root = URL.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try ShootStore.directory(root)
        let first = UUID(), second = UUID()
        let folder = try ShootStore.folder(in: root, shoot: first, name: "Timecode Test")
        #expect(folder.lastPathComponent == "Timecode Test")
        let retry = try ShootStore.folder(in: root, shoot: first, name: "New title")
        #expect(retry.resolvingSymlinksInPath().path == folder.resolvingSymlinksInPath().path)
        let duplicate = try ShootStore.folder(in: root, shoot: second, name: "Timecode Test")
        #expect(duplicate.lastPathComponent == "Timecode Test 2")
        let unsafe = try ShootStore.folder(in: root, shoot: UUID(), name: "../outside:folder")
        #expect(unsafe.deletingLastPathComponent().standardizedFileURL.path == root.standardizedFileURL.path)
        let legacy = UUID()
        try ShootStore.directory(root.appending(path: "Shoot \(legacy)"))
        #expect(try ShootStore.folder(in: root, shoot: legacy, name: "Old").lastPathComponent == "Shoot \(legacy)")
    }

    @MainActor @Test func fourPhonesFiveTakes() async throws
    {
        let root = URL.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let receiver = try ShootReceiver(folder: root, advertise: false) { _, _ in }
        defer { receiver.stop() }
        for _ in 0..<100 where receiver.port == nil { try await Task.sleep(for: .milliseconds(20)) }
        let endpoint = NWEndpoint.hostPort(host: "127.0.0.1", port: try #require(receiver.port))
        let shoot = UUID(), takes = (1...5).map { _ in UUID() }, code = receiver.code
        let phones = (1...4).map { _ in UUID() }
        try await withThrowingTaskGroup(of: Void.self) { group in
            for (camera, phone) in phones.enumerated()
            {
                group.addTask {
                    let movies = try takes.enumerated().map { index, take in
                        let source = root.appending(path: "\(phone)-\(index).source")
                        try Data([UInt8(camera), UInt8(index)]).write(to: source)
                        return ShootMovie(take: take, number: index + 1, url: source)
                    }
                    try await ShootTransfer.send(movies, shoot: shoot, phone: phone, name: "iPhone", sessionName: "Timecode Test", to: endpoint, code: code) { _ in }
                }
            }
            try await group.waitForAll()
        }
        for (camera, phone) in phones.enumerated()
        {
            for (index, take) in takes.enumerated()
            {
                let url = root.appending(path: "Timecode Test/Take \(index + 1) - \(take)/\(phone).mov")
                #expect(try Data(contentsOf: url) == Data([UInt8(camera), UInt8(index)]))
            }
        }
    }
}

extension ShootTransferTests
{
    /// Zeros that take no room on the disk
    private static func movie(bytes: UInt64, in folder: URL) throws -> ShootMovie
    {
        let url = folder.appending(path: "large.mov")
        try Data().write(to: url)
        let file = try FileHandle(forWritingTo: url)
        try file.truncate(atOffset: bytes)
        try file.close()
        return ShootMovie(take: UUID(), number: 1, url: url)
    }

    /// iOS ends apps that take 4 GB, which one long take in 4K has. Memory of tests that run meanwhile would count too, so it only runs when asked for:
    /// `GOSSAMER_MEMORY=1 swift test -c release -Xswiftc -enable-testing --filter checksumsOfLargeMovies`
    @Test(.enabled(if: ProcessInfo.processInfo.environment["GOSSAMER_MEMORY"] != nil))
    func checksumsOfLargeMoviesTakeLittleMemory() async throws
    {
        let root = URL.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let movie = try Self.movie(bytes: 3_000_000_000, in: root)
        let watch = MemoryWatch()
        try await Task.detached { _ = try ShootEntry(movie) }.value
        #expect(watch.finish() < 200_000_000)
    }
}

extension ShootTransferTests
{
    /// Hold the first two uploads at their resume offsets so scheduling does not
    /// depend on disk speed, file size or the order in which TCP connects.
    @MainActor @Test(.timeLimit(.minutes(1))) func queuedPhonesResumeInOrderAfterDisconnect() async throws
    {
        let root = URL.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try ShootStore.directory(root)
        let source = root.appending(path: "camera.mov")
        let bytes = Data(repeating: 17, count: 4096)
        try bytes.write(to: source)
        let movie = ShootMovie(take: UUID(), number: 1, url: source)
        let entry = try ShootEntry(movie)
        let shoot = UUID()
        var queued: [String] = []
        var admitted: [String] = []
        var verified: [URL] = []
        let receiver = try ShootReceiver(folder: root, advertise: false, verified: { verified.append($0) }) { camera, message in
            if message == "Queued" { queued.append(camera) }
            if message.hasPrefix("Receiving ") { admitted.append(camera) }
        }
        defer { receiver.stop() }
        for _ in 0..<100 where receiver.port == nil { try await Task.sleep(for: .milliseconds(20)) }
        let endpoint = NWEndpoint.hostPort(host: "127.0.0.1", port: try #require(receiver.port))
        let code = receiver.code
        let channels = (1...3).map { index in
            ShootChannel(NWConnection(to: endpoint, using: ShootChannel.parameters(code)), role: "Camera \(index)")
        }
        defer { channels.forEach { $0.close() } }
        for (index, channel) in channels.enumerated()
        {
            let manifest = ShootManifest(shoot: shoot, phone: UUID(), name: "Camera \(index + 1)", movies: [entry], canQueue: true)
            try await channel.send(manifest)
            let offset = try await channel.receive(Int64.self)
            try #require(offset == (index < 2 ? 0 : -1))
        }
        #expect(admitted.count == 2)
        #expect(queued.count == 1)

        let phone = UUID()
        let fourth = Task {
            try await ShootTransfer.send([movie], shoot: shoot, phone: phone, name: "Camera 4", to: endpoint, code: code) { _ in }
        }
        defer { fourth.cancel() }
        for _ in 0..<200 where queued.count < 2 { try await Task.sleep(for: .milliseconds(25)) }
        try #require(queued.count == 2)
        #expect(queued[0].hasPrefix("Camera 3 "))
        #expect(queued[1].hasPrefix("Camera 4 "))
        try await ShootTransfer.pair(to: endpoint, code: code)
        #expect(admitted.count == 2)
        #expect(verified.isEmpty)

        channels[0].close()
        var offset = try await channels[2].receive(Int64.self)
        while offset == -1 { offset = try await channels[2].receive(Int64.self) }
        #expect(offset == 0)
        #expect(Array(admitted.dropFirst(2)) == [queued[0]])
        channels[2].close()
        try await fourth.value
        for _ in 0..<100 where verified.isEmpty { try await Task.sleep(for: .milliseconds(20)) }
        #expect(Array(admitted.dropFirst(2)) == queued)
        #expect(verified.count == 1)
        let folder = try #require(verified.first)
        let destination = folder.appending(path: "Take 1 - \(movie.take)/\(phone).mov")
        #expect(try Data(contentsOf: destination) == bytes)
    }
}

extension ShootTransferTests
{
    @MainActor @Test(.timeLimit(.minutes(1))) func rememberedLeadGetsFreshUploadAccessAfterReceiverRestarts() async throws
    {
        let root = URL.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try ShootStore.directory(root)
        let credential = MacPairing(id: UUID(), code: ShootTransfer.newCode())
        var previous: String?
        for _ in 0..<2
        {
            let receiver = try ShootReceiver(folder: root, advertise: false, pairing: credential) { _, _ in }
            defer { receiver.stop() }
            for _ in 0..<100 where receiver.port == nil || receiver.pairingPort == nil
            {
                try await Task.sleep(for: .milliseconds(20))
            }
            let pairing = NWEndpoint.hostPort(host: "127.0.0.1", port: try #require(receiver.pairingPort))
            let upload = NWEndpoint.hostPort(host: "127.0.0.1", port: try #require(receiver.port))
            await #expect(throws: (any Error).self) {
                try await credential.reconnect(to: pairing, instance: UUID())
            }
            let temporary = try await credential.reconnect(to: pairing, instance: receiver.instance)
            #expect(temporary != credential.code)
            #expect(temporary != previous)
            try await ShootTransfer.pair(to: upload, code: temporary)
            if let previous
            {
                await #expect(throws: (any Error).self) { try await ShootTransfer.pair(to: upload, code: previous) }
            }
            previous = temporary
        }
    }
}

extension ShootTransferTests
{
    @MainActor @Test(.timeLimit(.minutes(1))) func streamingResumesAndVerifiesFullMovies() async throws
    {
        let root = URL.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try ShootStore.directory(root)
        var completed = 0
        let receiver = try ShootReceiver(folder: root, advertise: false, verified: { _ in completed += 1 }) { _, _ in }
        defer { receiver.stop() }
        for _ in 0..<100 where receiver.port == nil { try await Task.sleep(for: .milliseconds(20)) }
        let endpoint = NWEndpoint.hostPort(host: "127.0.0.1", port: try #require(receiver.port))
        let phone = UUID(), shoot = UUID()
        let folder = try ShootStore.folder(in: root, shoot: shoot, name: "Stream")
        let data = Data(repeating: 31, count: 1_048_581) + Data(repeating: 52, count: 1_048_606)
        let source = root.appending(path: "source.mov")
        try data.write(to: source)
        let first = ShootMovie(take: UUID(), number: 1, url: source)
        let second = ShootMovie(take: UUID(), number: 2, url: source)
        let entry = try ShootEntry(first)
        let partial = try ShootStore(folder, phone, entry)
        try partial.append(data.prefix(1_048_579))
        for round in 1...2
        {
            let receipts = try await ShootTransfer.sendVerified([first, second], shoot: shoot, phone: phone, name: "Phone",
                sessionName: "Stream", to: endpoint, code: receiver.code, streaming: true) { _ in }
            #expect(receipts == [first.take: entry.digest, second.take: entry.digest])
            let manifest = try JSONDecoder().decode(ShootManifest.self, from: Data(contentsOf: folder.appending(path: "\(phone).json")))
            #expect(manifest.movies.map(\.digest) == [entry.digest, entry.digest])
            #expect(try Data(contentsOf: partial.destination) == data)
            for _ in 0..<100 where completed < round { try await Task.sleep(for: .milliseconds(10)) }
            try #require(completed == round)
        }
    }

    @Test func invalidTrailerCannotPublishOrReplaceAMovie() throws
    {
        let folder = URL.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        try ShootStore.directory(folder)
        let url = folder.appending(path: "original.mov")
        let data = Data([5, 6, 7])
        try data.write(to: url)
        let phone = UUID(), movie = ShootMovie(take: UUID(), number: 1, url: url)
        let entry = try ShootEntry(movie, streaming: true)
        #expect(entry.digest.isEmpty)
        let wrong = Data(repeating: 0, count: 32)
        let failed = try ShootStore(folder, phone, entry, streaming: true)
        try failed.append(data)
        #expect(throws: (any Error).self) { try failed.finish(trailer: wrong) }
        #expect(!FileManager.default.fileExists(atPath: failed.destination.path))
        let valid = try ShootStore(folder, phone, entry, streaming: true)
        try valid.append(data)
        try valid.finish(trailer: ShootEntry.hash(url))
        let retry = try ShootStore(folder, phone, entry, streaming: true)
        #expect(throws: (any Error).self) { try retry.finish(trailer: wrong) }
        #expect(try Data(contentsOf: valid.destination) == data)
    }
}
