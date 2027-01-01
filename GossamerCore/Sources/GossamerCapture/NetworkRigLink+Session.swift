import Foundation

extension NetworkRigLink
{
    /// What the main phone invites others to
    public struct Session: Sendable, Hashable
    {
        public let name: String
        /// Stays the same when the session gets another name, but is new whenever a phone starts to lead
        public let id: String

        public init(name: String, id: String)
        {
            self.name = name.shortened(toBytes: 100)
            self.id = id
        }
    }
}
