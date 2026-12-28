import Foundation

extension MultipeerLink
{
    /// A phone nearby that leads a session
    public struct Leader: Sendable, Identifiable, Hashable
    {
        /// Stays the same when the phone gets another name
        public let id: String
        /// As people named the phone
        public let name: String
        public let session: Session
    }
}
