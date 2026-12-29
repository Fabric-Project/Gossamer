extension SavedSplat
{
    public struct Clip: Codable, Sendable
    {
        public let frames: Int, rate: Double

        public init(frames: Int, rate: Double)
        {
            self.frames = frames
            self.rate = rate
        }
    }
}
