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
