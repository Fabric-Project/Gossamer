import Foundation

extension JoinChoice
{
    /// Stay with a selected lead during a break. An explicit leave skips only that shoot.
    public static func automatic(
        nearby: [NetworkRigLink.Leader], trusted: [TrustedLead], skipped: Set<String>, following: NetworkRigLink.Leader?
    ) -> (leader: NetworkRigLink.Leader, choice: JoinChoice)?
    {
        for trust in trusted
        {
            guard let leader = nearby.first(where: trust.matches), !skipped.contains(leader.session.id) else { continue }
            if let following, !trust.matches(following) || following.session.id == leader.session.id { continue }
            return (leader, JoinChoice(allowTransfer: trust.allowsTransfer, allowCleanup: trust.allowsCleanup))
        }
        return nil
    }
}
