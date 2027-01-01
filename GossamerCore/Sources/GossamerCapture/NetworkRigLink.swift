import CryptoKit
import Foundation
import Network

/// One encrypted TCP connection per follower. All network state lives on queue.
public final class NetworkRigLink: RigLink, @unchecked Sendable
{
    private static let service = "_gossamer-cap._tcp"
    private let queue = DispatchQueue(label: "graphics.fabric.gossamer.link", qos: .userInitiated)
    private let role: Rig.Role
    private let name: String
    public let localID: String
    private let key: Curve25519.KeyAgreement.PrivateKey
    private var session: Session?
    private var listener: NWListener?
    private var browser: NWBrowser?
    private var running = false
    private var wanted: Leader?
    private var seen: [String: (leader: Leader, endpoint: NWEndpoint)] = [:]
    private var channels: [ObjectIdentifier: RigChannel] = [:]
    private var connected: [String] = []
    private let lock = NSLock()
    private var hears: (@Sendable (Data, String, Int64) -> Void)?, notes: (@Sendable ([String]) -> Void)?,
        finds: (@Sendable ([Leader]) -> Void)?

    public var received: (@Sendable (Data, String, Int64) -> Void)?
    {
        get { lock.withLock { hears } }
        set { lock.withLock { hears = newValue } }
    }
    public var changed: (@Sendable ([String]) -> Void)?
    {
        get { lock.withLock { notes } }
        set { lock.withLock { notes = newValue } }
    }
    /// Main phones nearby, for a follower
    public var found: (@Sendable ([Leader]) -> Void)?
    {
        get { lock.withLock { finds } }
        set { lock.withLock { finds = newValue } }
    }

    public init(role: Rig.Role, name: String, phone: UUID, session: Session? = nil, identity: Curve25519.KeyAgreement.PrivateKey? = nil)
    {
        key = identity ?? Curve25519.KeyAgreement.PrivateKey()
        self.role = role
        self.name = name.shortened(toBytes: 40)
        localID = phone.uuidString
        self.session = session
    }

    private static func parameters() -> NWParameters
    {
        let tcp = NWProtocolTCP.Options()
        tcp.noDelay = true
        tcp.enableKeepalive = true
        tcp.keepaliveIdle = 5
        tcp.keepaliveInterval = 2
        tcp.keepaliveCount = 3
        let parameters = NWParameters(tls: nil, tcp: tcp)
        parameters.includePeerToPeer = true
        return parameters
    }

    public func start()
    {
        queue.async { [self] in
            guard !running else { return }
            running = true
            discover()
        }
    }

    private func discover()
    {
        guard running else { return }
        if role == .main
        {
            guard session != nil else { return }
            guard let listener = try? NWListener(using: Self.parameters()) else { retryDiscovery(); return }
            self.listener = listener
            advertise()
            listener.newConnectionHandler = { [weak self, weak listener] connection in
                guard let self, let listener, self.listener === listener, self.channels.count < 31 else
                {
                    connection.cancel()
                    return
                }
                self.open(connection, leaderKey: nil)
            }
            listener.stateUpdateHandler = { [weak self, weak listener] state in
                guard case .failed = state, let self, let listener, self.listener === listener else { return }
                self.retryDiscovery()
            }
            listener.start(queue: queue)
        }
        else
        {
            let browser = NWBrowser(for: .bonjourWithTXTRecord(type: Self.service, domain: nil), using: Self.parameters())
            self.browser = browser
            browser.browseResultsChangedHandler = { [weak self, weak browser] results, _ in
                guard let self, let browser, self.browser === browser else { return }
                self.update(results)
            }
            browser.stateUpdateHandler = { [weak self, weak browser] state in
                guard case .failed = state, let self, let browser, self.browser === browser else { return }
                self.retryDiscovery()
            }
            browser.start(queue: queue)
        }
    }

    /// Refresh Bonjour after suspension without dropping live connections.
    public func resumeDiscovery()
    {
        queue.async { [self] in
            guard running else { return }
            stopDiscovery()
            discover()
        }
    }

    private func stopDiscovery()
    {
        listener?.cancel()
        listener = nil
        browser?.cancel()
        browser = nil
        seen.removeAll()
    }

    private func retryDiscovery()
    {
        stopDiscovery()
        queue.asyncAfter(deadline: .now() + 2) { [weak self] in
            guard let self, self.listener == nil, self.browser == nil else { return }
            self.discover()
        }
    }

    private func advertise()
    {
        guard let session else { return }
        let record = NWTXTRecord([
            "version": "3", "phone": localID, "name": name, "session": session.name, "id": session.id,
            "key": key.publicKey.rawRepresentation.base64EncodedString()
        ])
        listener?.service = .init(name: localID, type: Self.service, txtRecord: record)
    }

    public func rename(_ session: Session)
    {
        queue.async { [self] in
            self.session = session
            advertise()
        }
    }

    private func update(_ results: Set<NWBrowser.Result>)
    {
        seen.removeAll(keepingCapacity: true)
        for result in results
        {
            guard case .bonjour(let info) = result.metadata, info["version"] == "3",
                let phone = info["phone"], UUID(uuidString: phone) != nil, phone != localID,
                let name = info["name"], let title = info["session"], let id = info["id"],
                let encoded = info["key"], let publicKey = Data(base64Encoded: encoded), publicKey.count == 32
            else { continue }
            let leader = Leader(id: phone, name: name, session: Session(name: title, id: id), publicKey: publicKey)
            seen[phone] = (leader, result.endpoint)
        }
        found?(seen.values.map(\.leader).sorted { $0.id < $1.id })
        connect()
    }

    public func join(_ leader: Leader)
    {
        queue.async { [self] in
            if wanted?.id != leader.id || wanted?.session.id != leader.session.id { disconnect() }
            wanted = leader
            connect()
        }
    }

    private func connect()
    {
        guard running, role == .follower, channels.isEmpty, let wanted, let target = seen[wanted.id],
            target.leader.session.id == wanted.session.id, target.leader.publicKey == wanted.publicKey
        else { return }
        open(NWConnection(to: target.endpoint, using: Self.parameters()), leaderKey: wanted.publicKey)
    }

    public func leave()
    {
        queue.async { [self] in disconnect() }
    }

    private func disconnect()
    {
        wanted = nil
        for channel in channels.values { channel.close() }
        channels.removeAll()
        notifyPeers()
    }

    public func stop()
    {
        queue.async { [self] in
            running = false
            stopDiscovery()
            disconnect()
        }
    }

    private func open(_ connection: NWConnection, leaderKey: Data?)
    {
        guard let sessionID = (role == .main ? session : wanted?.session)?.id else { connection.cancel(); return }
        let channel = RigChannel(connection, queue: queue, sessionID: sessionID)
        channels[ObjectIdentifier(channel)] = channel
        channel.start(localID: localID, key: key, leaderKey: leaderKey) { [weak self] channel, data, time in
            guard let self, self.channels[ObjectIdentifier(channel)] != nil else { return }
            if let data, let peer = channel.peer
            {
                self.received?(data, peer, time)
                return
            }
            if let peer = channel.peer
            {
                guard peer != self.localID, self.role == .main || peer == self.wanted?.id,
                    !self.channels.values.contains(where: { $0 !== channel && $0.peer == peer })
                else { channel.close(); return }
            }
            else
            {
                self.channels[ObjectIdentifier(channel)] = nil
                if self.role == .follower
                {
                    self.queue.asyncAfter(deadline: .now() + 2) { [weak self] in self?.connect() }
                }
            }
            self.notifyPeers()
        }
    }

    private func notifyPeers()
    {
        let peers = channels.values.compactMap(\.peer).sorted()
        guard peers != connected else { return }
        connected = peers
        changed?(peers)
    }

    public func send(_ data: Data, to: String?, reliable: Bool)
    {
        queue.async { [self] in
            for channel in channels.values where channel.peer != nil && (to == nil || channel.peer == to)
            {
                channel.send(data, reliable: reliable)
            }
        }
    }
}
