import CryptoKit
import Foundation
import Testing
@testable import GossamerCapture

struct SessionHistoryTests
{
    private let key = Data(repeating: 7, count: 32)
    private let folder = URL.temporaryDirectory.appending(path: UUID().uuidString)

    private func session(_ id: UUID = UUID()) -> SavedSession
    {
        SavedSession(id: id, name: "Warehouse", settings: RigSettings(), leadID: "Lead", leadKey: key)
    }

    @Test func invitationChoicesAreIndependent() throws
    {
        let leader = NetworkRigLink.Leader(id: "Lead", name: "Camera", session: session().session, publicKey: key)
        for allowed in [false, true]
        {
            let once = JoinChoice(allowTransfer: allowed)
            #expect(once.allowTransfer == allowed)
            #expect(once.trust(for: leader) == nil)
            let remembered = JoinChoice(allowTransfer: allowed, remember: true)
            let trust = try #require(remembered.trust(for: leader))
            #expect(trust.matches(leader))
            #expect(trust.allowsTransfer(to: leader) == allowed)
        }
    }

    @Test func leavingOneSessionKeepsTrustForTheNext() throws
    {
        let first = NetworkRigLink.Leader(id: "Lead", name: "Camera", session: session().session, publicKey: key)
        let next = NetworkRigLink.Leader(id: first.id, name: "Renamed", session: session().session, publicKey: key)
        let trust = try #require(JoinChoice(allowTransfer: true, remember: true).trust(for: first))
        let skipped: Set<String> = [first.session.id]
        #expect(JoinChoice.automatic(nearby: [first], trusted: [trust], skipped: skipped, following: nil) == nil)
        let match = JoinChoice.automatic(nearby: [next], trusted: [trust], skipped: skipped, following: nil)
        #expect(match?.leader == next)
        #expect(match?.choice.allowTransfer == true)
        #expect(JoinChoice.automatic(nearby: [next], trusted: [trust], skipped: [], following: first)?.leader == next)
        #expect(JoinChoice.automatic(nearby: [first], trusted: [trust], skipped: [], following: first) == nil)
        let other = NetworkRigLink.Leader(id: "Other", name: first.name, session: session().session, publicKey: key)
        #expect(JoinChoice.automatic(nearby: [other], trusted: [TrustedLead(other)], skipped: [], following: first) == nil)
    }

    @Test func sameNameNewSessionAndResumeAfterRelaunch() throws
    {
        defer { try? FileManager.default.removeItem(at: folder) }
        let file = folder.appending(path: "history.json")
        var history = try SessionHistory(file: file)
        let morning = session(), afternoon = session()
        try history.open(morning)
        let url = folder.appending(path: "first.mov")
        try Data([1, 2, 3]).write(to: url)
        try history.update {
            $0.settings.frameRate = 24
            try $0.saved(take: UUID(), number: 3, url: url)
            $0.heard(2)
        }
        try history.open(afternoon)
        #expect(history.active?.nextTake.number == 1)
        #expect(history.active?.movies(in: folder).isEmpty == true)
        history.close()
        #expect(history.active == nil)
        var restored = try SessionHistory(file: file)
        #expect(restored.active == nil)
        #expect(restored.sessions.count == 2)
        let archived = try #require(restored.sessions.first { $0.id == morning.id })
        #expect(archived.movies(in: folder).map(\.url) == [url])
        var renamed = morning
        renamed.name = "Pickup"
        try restored.open(renamed)
        #expect(restored.activeID == morning.id)
        #expect(restored.active?.settings.frameRate == 24)
        #expect(restored.active?.nextTake == Take.Label(session: "Pickup", number: 4))
        #expect(restored.active?.movies(in: folder).map(\.url) == [url])
        let other = SavedSession(id: morning.id, name: "Pickup", settings: RigSettings(), leadID: "Lead", leadKey: Data())
        #expect(throws: (any Error).self) { try restored.open(other) }
        #expect(restored.activeID == morning.id)
    }

    @Test func cleanupRequiresReceiptsForEveryUnchangedMovie() throws
    {
        defer { try? FileManager.default.removeItem(at: folder) }
        let file = folder.appending(path: "history.json")
        var history = try SessionHistory(file: file)
        let shoot = session()
        try history.open(shoot)
        let first = UUID(), second = UUID()
        let one = folder.appending(path: "one.mov"), two = folder.appending(path: "two.mov")
        let standalone = folder.appending(path: "standalone.mov")
        try Data([1, 2, 3]).write(to: one)
        try Data([4, 5, 6]).write(to: two)
        try Data([7]).write(to: standalone)
        try history.update {
            try $0.saved(take: first, number: 1, url: one)
            try $0.saved(take: second, number: 2, url: two)
        }
        let firstDigest = Data(SHA256.hash(data: Data([1, 2, 3])))
        let secondDigest = Data(SHA256.hash(data: Data([4, 5, 6])))
        try history.update { $0.verified([first: firstDigest]) }
        let partial = try #require(history.active)
        #expect(throws: (any Error).self) { try partial.checkedFiles(partial.recordings, in: folder) }
        history.close()
        try history.update(shoot.id) { $0.verified([second: secondDigest]) }
        let saved = try #require(SessionHistory(file: file).sessions.first)
        #expect(try saved.checkedFiles(saved.recordings, in: folder) == [one, two])
        #expect(throws: (any Error).self) { try saved.checkedFiles([saved.recordings[0]], in: folder) }
        try Data([6, 5, 4]).write(to: two)
        #expect(throws: (any Error).self) { try saved.checkedFiles(saved.recordings, in: folder) }
        #expect(try Data(contentsOf: one) == Data([1, 2, 3]))
        #expect(try Data(contentsOf: standalone) == Data([7]))
        try FileManager.default.removeItem(at: two)
        #expect(saved.movies(in: folder).map(\.url) == [one])
    }

    @Test func cleanupKeepsActiveNumberingAndRemovesOnlyTheSelectedArchive() throws
    {
        defer { try? FileManager.default.removeItem(at: folder) }
        let file = folder.appending(path: "history.json")
        var history = try SessionHistory(file: file)
        let earlier = session(), current = session()
        try history.open(earlier)
        try history.open(current)
        try history.update { $0.heard(6) }
        try history.finishCleanup(of: current.id)
        #expect(history.active?.nextTake.number == 7)
        try history.finishCleanup(of: earlier.id)
        #expect(try SessionHistory(file: file).sessions.map(\.id) == [current.id])
    }
}

extension SessionHistoryTests
{
    @Test func rememberedSendingDoesNotAuthorizeDeletion() throws
    {
        let leader = NetworkRigLink.Leader(id: "Lead", name: "Camera", session: session().session, publicKey: key)
        let sending = try #require(JoinChoice(allowTransfer: true, remember: true).trust(for: leader))
        #expect(!sending.allowsCleanup)
        let consent = JoinChoice(allowTransfer: true, allowCleanup: true, remember: true)
        let trust = try #require(consent.trust(for: leader))
        var saved = try JSONDecoder().decode(TrustedLead.self, from: JSONEncoder().encode(trust))
        #expect(JoinChoice.automatic(nearby: [leader], trusted: [saved], skipped: [], following: nil)?.choice.allowCleanup == true)
        saved.allowsCleanup = false
        #expect(saved.allowsTransfer)
        #expect(JoinChoice.automatic(nearby: [leader], trusted: [saved], skipped: [], following: nil)?.choice.allowCleanup == false)
    }
}
