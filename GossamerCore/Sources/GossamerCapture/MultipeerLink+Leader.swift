import Foundation
import MultipeerConnectivity

extension MultipeerLink
{
    public struct Leader: Sendable, Identifiable, Hashable
    {
        public let id: String
        /// As people named the phone
        public let name: String
    }
}
