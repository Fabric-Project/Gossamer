import Foundation

/// A name is only a label. Both the device ID and its key must match.
public struct TrustedLead: Codable, Sendable, Identifiable
{
    public let id: String
    public let name: String
    private let publicKey: Data
    // Older trust records only granted auto-join.
    private var transferPermission: Bool?
    private var cleanupPermission: Bool?

    public var allowsCleanup: Bool
    {
        get { cleanupPermission == true }
        set { cleanupPermission = newValue }
    }

    public var allowsTransfer: Bool
    {
        get { transferPermission == true }
        set { transferPermission = newValue }
    }

    public func allowsTransfer(to leader: NetworkRigLink.Leader) -> Bool
    {
        allowsTransfer && matches(leader)
    }

    public init(_ leader: NetworkRigLink.Leader)
    {
        id = leader.id
        name = leader.name
        publicKey = leader.publicKey
    }

    public func matches(_ leader: NetworkRigLink.Leader) -> Bool
    {
        id == leader.id && publicKey == leader.publicKey
    }
}
