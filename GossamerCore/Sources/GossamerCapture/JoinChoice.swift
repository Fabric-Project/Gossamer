import Foundation

/// A one-off invitation can authorize this shoot without trusting any future shoot.
public struct JoinChoice: Sendable
{
    public var allowTransfer: Bool
    public var allowCleanup: Bool
    public var remember: Bool

    public init(allowTransfer: Bool = false, allowCleanup: Bool = false, remember: Bool = false)
    {
        self.allowTransfer = allowTransfer
        self.allowCleanup = allowCleanup
        self.remember = remember
    }

    public func trust(for leader: NetworkRigLink.Leader) -> TrustedLead?
    {
        guard remember else { return nil }
        var trust = TrustedLead(leader)
        trust.allowsTransfer = allowTransfer
        trust.allowsCleanup = allowCleanup
        return trust
    }
}
