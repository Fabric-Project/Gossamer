import Foundation

extension Rig
{
    public struct State: Sendable
    {
        /// Everyone else
        public var phones: [String: RigStatus] = [:]
        public var clockError: Int64?
        /// Whether a take is going on, or ended so recently that the next one can't start yet. Only the main phone knows.
        public var hasTake = false
    }
}
