import Foundation
import MultipeerConnectivity

/// Finds other phones with Gossamer Capture nearby and carries messages, over whatever they share: Bluetooth, Wi-Fi between phones, or a network.
///
/// The main phone makes itself known; others see it, and join when someone asks them to. One session holds 8 phones.
public final class MultipeerLink: NSObject, RigLink, @unchecked Sendable
{ // What changes is behind `lock`.
    private static let service = "gossamer-cap", version = "2"

    private let role: Rig.Role
    private let me: MCPeerID
    private let name: String, phone: UUID
    private let session: MCSession
    private var advertiser: MCNearbyServiceAdvertiser?, browser: MCNearbyServiceBrowser?
    private let lock = NSLock()
    private var seen: [MCPeerID: Leader] = [:]
    /// The one to join, also again after a break
    private var selectedPeer: MCPeerID?
    private var wanted: String?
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

    /// `phone` tells phones with the same name apart. Only the main phone has a `session` to invite others to.
    public init(role: Rig.Role, name: String, phone: UUID, session invites: Session? = nil)
    {
        self.role = role
        // At most 63 bytes, and the same phone has to have the same name each time.
        self.name = name.shortened(toBytes: 40)
        self.phone = phone
        me = MCPeerID(displayName: "\(self.name) \(phone.uuidString.prefix(4))")
        session = MCSession(peer: me, securityIdentity: nil, encryptionPreference: .required)
        super.init()
        session.delegate = self
        if let invites, role == .main
        {
            advertiser = advertiser(of: invites)
        }
        else if role == .follower
        {
            browser = MCNearbyServiceBrowser(peer: me, serviceType: Self.service)
            browser?.delegate = self
        }
    }

    private func advertiser(of session: Session) -> MCNearbyServiceAdvertiser
    {
        let info = [
            "version": Self.version, "name": name, "phone": phone.uuidString, "session": session.name, "sessionID": session.id
        ]
        let advertiser = MCNearbyServiceAdvertiser(peer: me, discoveryInfo: info, serviceType: Self.service)
        advertiser.delegate = self
        return advertiser
    }

    /// Gives the session another name. Phones that joined it stay.
    public func rename(_ session: Session)
    {
        advertiser?.stopAdvertisingPeer()
        advertiser = advertiser(of: session)
        advertiser?.startAdvertisingPeer()
    }

    public func start()
    {
        advertiser?.startAdvertisingPeer()
        browser?.startBrowsingForPeers()
    }

    public func stop()
    {
        lock.withLock { wanted = nil; selectedPeer = nil }
        advertiser?.stopAdvertisingPeer()
        browser?.stopBrowsingForPeers()
        session.disconnect()
    }

    public func join(_ leader: Leader)
    {
        lock.withLock { wanted = leader.id }
        invite()
    }

    public func leave()
    {
        lock.withLock { wanted = nil; selectedPeer = nil }
        session.disconnect()
    }

    private func invite()
    {
        let peer = lock.withLock { wanted.flatMap { id in seen.first { $0.value.id == id }?.key } }
        guard let peer, !session.connectedPeers.contains(peer) else
        {
            return
        }
        lock.withLock { selectedPeer = peer }
        browser?.invitePeer(peer, to: session, withContext: nil, timeout: 10)
    }

    public func send(_ data: Data, to: String?, reliable: Bool)
    {
        let peers = session.connectedPeers.filter { to == nil || $0.displayName == to }
        guard !peers.isEmpty else
        {
            return
        }
        try? session.send(data, toPeers: peers, with: reliable ? .reliable : .unreliable)
    }
}

extension MultipeerLink: MCNearbyServiceAdvertiserDelegate, MCNearbyServiceBrowserDelegate
{
    /// Whoever asks to join was told so by the person holding it.
    public func advertiser(
        _ advertiser: MCNearbyServiceAdvertiser, didReceiveInvitationFromPeer peer: MCPeerID, withContext context: Data?,
        invitationHandler: @escaping (Bool, MCSession?) -> Void
    )
    {
        invitationHandler(session.connectedPeers.count < kMCSessionMaximumNumberOfPeers - 1, session)
    }

    public func browser(_ browser: MCNearbyServiceBrowser, foundPeer peer: MCPeerID, withDiscoveryInfo info: [String: String]?)
    {
        guard let info, let leader = Self.leader(info) else
        {
            return
        }
        let (leaders, tell) = lock.withLock { () -> ([Leader], (@Sendable ([Leader]) -> Void)?) in
            seen = seen.filter { $0.value.id != leader.id } // It may have had another name.
            seen[peer] = leader
            return (Array(Set(seen.values)).sorted { $0.id < $1.id }, finds)
        }
        tell?(leaders)
        invite() // Only if it is the one to join
    }

    private static func leader(_ info: [String: String]) -> Leader?
    {
        guard info["version"] == version, let name = info["name"], let phone = info["phone"], let session = info["session"],
            let sessionID = info["sessionID"]
        else
        {
            return nil
        }
        return Leader(id: phone, name: name, session: Session(name: session, id: sessionID))
    }

    public func browser(_ browser: MCNearbyServiceBrowser, lostPeer peer: MCPeerID)
    {
        let (leaders, tell) = lock.withLock { () -> ([Leader], (@Sendable ([Leader]) -> Void)?) in
            seen[peer] = nil
            return (Array(Set(seen.values)).sorted { $0.id < $1.id }, finds)
        }
        tell?(leaders)
    }
}

extension MultipeerLink: MCSessionDelegate
{
    public func session(_ session: MCSession, peer: MCPeerID, didChange state: MCSessionState)
    {
        if state != .connecting
        {
            changed?(session.connectedPeers.map(\.displayName))
        }
        guard state == .notConnected, role == .follower else
        {
            return
        }
        DispatchQueue.global().asyncAfter(deadline: .now() + 2) { [weak self] in self?.invite() }
    }

    public func session(_ session: MCSession, didReceive data: Data, fromPeer peer: MCPeerID)
    {
        let now = hostNanoseconds()
        // Only the leader this phone chose may give it recording or transfer instructions.
        if role == .follower, !lock.withLock({ peer == selectedPeer }) { return }
        received?(data, peer.displayName, now)
    }

    public func session(_ session: MCSession, didReceive stream: InputStream, withName name: String, fromPeer peer: MCPeerID) {}
    public func session(
        _ session: MCSession, didStartReceivingResourceWithName name: String, fromPeer peer: MCPeerID, with progress: Progress
    ) {}
    public func session(
        _ session: MCSession, didFinishReceivingResourceWithName name: String, fromPeer peer: MCPeerID, at url: URL?,
        withError error: (any Error)?
    ) {}
}
