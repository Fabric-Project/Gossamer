extension SavedSplat
{
    /// How training went, as measured back then
    public struct Results: Codable, Sendable
    {
        /// How close the splat comes to its photos and to those held out, in dB
        public let match: Double, heldMatch: Double?
        public let loss: Double
        public let seconds: Double

        public init(match: Double, heldMatch: Double?, loss: Double, seconds: Double)
        {
            self.match = match
            self.heldMatch = heldMatch
            self.loss = loss
            self.seconds = seconds
        }
    }
}
