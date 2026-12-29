import Foundation

extension Take
{
    /// What people call it: the session that the phones joined, and which take of it this is, from 1 on
    public struct Label: Codable, Sendable, Hashable
    {
        public var session: String
        public var number: Int

        public init(session: String, number: Int)
        {
            self.session = session
            self.number = number
        }
    }
}
