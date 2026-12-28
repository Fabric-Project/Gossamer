extension SavedCameras
{
    /// How the photos or movies were used. All of it may be missing.
    public struct Use: Codable, Sendable
    {
        public var lens: String?
        public var frames: Int?
        /// What lined the movies up, and by how many frames each was nudged since
        public var clock: String?
        public var nudges: [Int]?
        /// Settings by name, so that new ones don't need a new version
        public var settings: [String: Double] = [:]

        public init() {}
    }
}
