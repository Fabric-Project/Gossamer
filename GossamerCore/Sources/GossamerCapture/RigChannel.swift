import CryptoKit
import Foundation
import Network

/// Confined to the link's serial queue. Bonjour supplies the lead's public key.
/// Discovery itself is unauthenticated. A fresh challenge and follower key bind
/// each stream to this connection, including after a reconnect.
final class RigChannel: @unchecked Sendable
{
    private let sessionID: String
    private let connection: NWConnection
    private let queue: DispatchQueue
    private var event: (@Sendable (RigChannel, Data?, Int64) -> Void)?
    private(set) var peer: String?
    private var outbound: SymmetricKey?
    private var inbound: SymmetricKey?
    private var sent: UInt64 = 0
    private var received: UInt64 = 0
    private var pending = 0
    private static let limit = 256 * 1024

    init(_ connection: NWConnection, queue: DispatchQueue, sessionID: String)
    {
        self.sessionID = sessionID
        self.connection = connection
        self.queue = queue
    }

    func start(
        localID: String, key: Curve25519.KeyAgreement.PrivateKey, leaderKey: Data?,
        event: @escaping @Sendable (RigChannel, Data?, Int64) -> Void
    )
    {
        self.event = event
        connection.stateUpdateHandler = { [weak self] state in
            guard let self else { return }
            switch state
            {
            case .ready:
                self.handshake(localID, key, leaderKey)
            case .failed, .cancelled, .waiting:
                self.close()
            default: break
            }
        }
        queue.asyncAfter(deadline: .now() + 10) { [weak self] in
            if self?.peer == nil { self?.close() }
        }
        connection.start(queue: queue)
    }

    func close()
    {
        let notify = event
        event = nil
        peer = nil
        connection.cancel()
        notify?(self, nil, hostNanoseconds())
    }

    private func handshake(_ localID: String, _ key: Curve25519.KeyAgreement.PrivateKey, _ leaderKey: Data?)
    {
        if let leaderKey
        {
            let ephemeral = Curve25519.KeyAgreement.PrivateKey()
            write(ephemeral.publicKey.rawRepresentation)
            read(32) { channel, challenge in
                try channel.establish(localID, ephemeral, leaderKey, challenge, leading: false)
            }
        }
        else
        {
            let challenge = SymmetricKey(size: .bits256).withUnsafeBytes { Data($0) }
            write(challenge)
            read(32) { channel, publicKey in
                try channel.establish(localID, key, publicKey, challenge, leading: true)
            }
        }
    }

    private func establish(
        _ localID: String, _ key: Curve25519.KeyAgreement.PrivateKey, _ remote: Data, _ challenge: Data, leading: Bool
    ) throws
    {
        let publicKey = try Curve25519.KeyAgreement.PublicKey(rawRepresentation: remote)
        let secret = try key.sharedSecretFromKeyAgreement(with: publicKey)
        let keys = ["lead", "follow"].map { direction in
            secret.hkdfDerivedSymmetricKey(
                using: SHA256.self, salt: challenge, sharedInfo: Data("Gossamer Capture 3 \(direction) \(sessionID)".utf8), outputByteCount: 32
            )
        }
        outbound = keys[leading ? 0 : 1]
        inbound = keys[leading ? 1 : 0]
        send(Data(localID.utf8), reliable: true)
        readFrame()
    }

    func send(_ data: Data, reliable: Bool)
    {
        guard let outbound, event != nil, reliable || pending == 0 else { return }
        guard pending < 128, data.count <= Self.limit else { close(); return }
        let sequence = withUnsafeBytes(of: sent.bigEndian) { Data($0) }
        guard let payload = try? AES.GCM.seal(data, using: outbound, authenticating: sequence).combined else
        {
            close()
            return
        }
        sent += 1
        write(withUnsafeBytes(of: UInt32(payload.count).bigEndian) { Data($0) } + payload)
    }

    private func write(_ data: Data)
    {
        pending += 1
        connection.send(content: data, completion: .contentProcessed { [weak self] error in
            self?.pending -= 1
            if error != nil { self?.close() }
        })
    }

    private func readFrame()
    {
        read(4) { channel, header in
            let size = header.reduce(0) { ($0 << 8) | Int($1) }
            guard (28...(Self.limit + 28)).contains(size) else { channel.close(); return }
            channel.read(size) { channel, payload in try channel.deliver(payload) }
        }
    }

    private func deliver(_ payload: Data) throws
    {
        let time = hostNanoseconds()
        guard let inbound else { close(); return }
        let sequence = withUnsafeBytes(of: received.bigEndian) { Data($0) }
        let data = try AES.GCM.open(AES.GCM.SealedBox(combined: payload), using: inbound, authenticating: sequence)
        received += 1
        if peer == nil
        {
            guard let id = UUID(uuidString: String(decoding: data, as: UTF8.self)) else { close(); return }
            peer = id.uuidString
            event?(self, nil, time)
        }
        else
        {
            event?(self, data, time)
        }
        if event != nil { readFrame() }
    }

    private func read(_ count: Int, then: @escaping @Sendable (RigChannel, Data) throws -> Void)
    {
        connection.receive(minimumIncompleteLength: count, maximumLength: count) { [weak self] data, _, _, error in
            guard let self, self.event != nil else { return }
            guard error == nil, let data, data.count == count else { self.close(); return }
            do { try then(self, data) }
            catch { self.close() }
        }
    }
}
