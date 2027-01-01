import Foundation
import Synchronization
import Testing

@testable import GossamerCapture

/// Requires Bonjour and local network access. Each phone has its own browser and TCP connection.
@Suite(.serialized) struct NetworkRigLinkTests
{
    private func waitForNetwork(_ condition: () -> Bool) async throws
    {
        let deadline = ContinuousClock.now + .seconds(30)
        while !condition()
        {
            try #require(ContinuousClock.now < deadline, "Timed out waiting for the rig")
            try await Task.sleep(for: .milliseconds(25))
        }
    }

    @Test func thirtyTwoPhonesExchangeMessagesAndReconnect() async throws
    {
        let session = NetworkRigLink.Session(name: "Test", id: UUID().uuidString)
        let lead = NetworkRigLink(role: .main, name: "Lead", phone: UUID(), session: session)
        let followers = (1...31).map { _ in NetworkRigLink(role: .follower, name: "Camera", phone: UUID()) }
        defer {
            for follower in followers { follower.stop() }
            lead.stop()
        }
        let expected = Set(followers.map(\.localID))
        let membership = Mutex<[Set<String>]>([])
        let replies = Mutex<[Data: Set<String>]>([:])
        lead.changed = { peers in membership.withLock { $0.append(Set(peers)) } }
        lead.received = { data, peer, _ in
            replies.withLock { messages in _ = messages[data, default: []].insert(peer) }
        }
        let leadID = lead.localID
        lead.start()
        for follower in followers
        {
            let joined = Mutex(false)
            follower.found = { [weak follower] leaders in
                guard let selected = leaders.first(where: { $0.id == leadID && $0.session == session }) else { return }
                joined.withLock { alreadyJoined in
                    guard !alreadyJoined else { return }
                    alreadyJoined = true
                    follower?.join(selected)
                }
            }
            follower.received = { [weak follower] data, peer, _ in
                guard peer == leadID else { return }
                follower?.send(data, to: peer, reliable: true)
            }
            follower.start()
        }
        try await waitForNetwork { membership.withLock { $0.last == expected } }
        let before = Data("before".utf8)
        lead.send(before, to: nil, reliable: true)
        try await waitForNetwork { replies.withLock { $0[before] == expected } }

        // Drop the sockets while keeping the listener and advertisement alive.
        // The discovery callback above never calls join a second time.
        lead.leave()
        try await waitForNetwork {
            membership.withLock { history in history.contains([]) && history.last == expected }
        }
        let after = Data("after".utf8)
        lead.send(after, to: nil, reliable: true)
        try await waitForNetwork { replies.withLock { $0[after] == expected } }

        let departing = try #require(followers.first)
        departing.leave()
        let remaining = expected.subtracting([departing.localID])
        try await waitForNetwork { membership.withLock { $0.last == remaining } }
        // Wait beyond the automatic retry interval. An explicit leave must stick.
        try await Task.sleep(for: .seconds(3))
        #expect(membership.withLock { $0.last == remaining })
    }
}

extension NetworkRigLinkTests
{
    @Test func trustedLeadSurvivesRenamingButRequiresItsOriginalKeyAndID() throws
    {
        let id = UUID().uuidString
        let key = Data(repeating: 1, count: 32)
        let initial = NetworkRigLink.Leader(id: id, name: "Lead", session: .init(name: "First", id: "1"), publicKey: key)
        let saved = try JSONEncoder().encode(TrustedLead(initial))
        let trusted = try JSONDecoder().decode(TrustedLead.self, from: saved)
        let next = NetworkRigLink.Session(name: "Second", id: "2")
        #expect(trusted.matches(.init(id: id, name: "Renamed", session: next, publicKey: key)))
        #expect(!trusted.matches(.init(id: id, name: "Lead", session: next, publicKey: Data(repeating: 2, count: 32))))
        #expect(!trusted.matches(.init(id: UUID().uuidString, name: "Lead", session: next, publicKey: key)))
    }
}

extension NetworkRigLinkTests
{
    @Test func transferPermissionRequiresExplicitConsentAndTheSameLead() throws
    {
        let id = UUID().uuidString
        let key = Data(repeating: 3, count: 32)
        let first = NetworkRigLink.Leader(id: id, name: "Lead", session: .init(name: "One", id: "1"), publicKey: key)
        let next = NetworkRigLink.Session(name: "Two", id: "2")
        let renamed = NetworkRigLink.Leader(id: id, name: "Renamed", session: next, publicKey: key)
        let encoder = JSONEncoder(), decoder = JSONDecoder()
        let legacy = try encoder.encode(["id": id, "name": "Lead", "publicKey": key.base64EncodedString()])
        var trust = try decoder.decode(TrustedLead.self, from: legacy)
        #expect(trust.matches(first))
        #expect(!trust.allowsTransfer(to: first))
        #expect(!TrustedLead(first).allowsTransfer(to: first))
        trust.allowsTransfer = true
        var restored = try decoder.decode(TrustedLead.self, from: encoder.encode(trust))
        #expect(restored.allowsTransfer(to: renamed))
        #expect(!restored.allowsTransfer(to: .init(id: id, name: "Lead", session: next, publicKey: Data(repeating: 4, count: 32))))
        #expect(!restored.allowsTransfer(to: .init(id: UUID().uuidString, name: "Lead", session: next, publicKey: key)))
        restored.allowsTransfer = false
        let revoked = try decoder.decode(TrustedLead.self, from: encoder.encode(restored))
        #expect(revoked.matches(renamed))
        #expect(!revoked.allowsTransfer(to: renamed))
    }
}
