import Foundation

extension Rig
{
    /// A take by this phone's own clock
    public struct LocalTake: Sendable, Equatable
    {
        public var take: Take
        public var start: Int64
        public var stop: Int64?
        /// By how much `start` may be wrong
        public var error: Int64
    }
}
