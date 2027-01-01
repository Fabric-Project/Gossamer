#if os(macOS) // Moving splats are only made on Macs.
    public struct MovieSettings: Sendable
    {
        /// Which part of the movies to use, in seconds since the last of them starts.
        public var start = 0.0, length = 2.0
        /// Nil for all frames of the slowest movie. Faster ones leave some out, so that all cameras show each moment. A number leaves out more, down to
        /// about so many per second. Between frames, the splat moves smoothly at any rate.
        public var frameRate: Double?
        /// Longest side in pixels of the frames to train on, nil for full size.
        public var longestSide: Int? = 1920
        public var training = TrainingOptions()
        /// Movies of Gossamer Capture bring LiDAR's depth along, which is more exact than what a network sees.
        public var usesLidar = true

        /// Whether the cameras moved while they filmed, such as phones in hands. Then each frame's camera is found on its own. Cameras on stands are found
        /// more exactly if this is off, and may be farther apart.
        public var camerasMove = false
        /// The same as in `SplatSettings`. Only for cameras that moved: others are few, and always compared in full.
        public var matches = MatchCount.fast, retries = 1
        /// Keeps one camera out of training, to see how well the splat shows a view it never learned from. Takes at least 4 movies.
        public var holdsOut = false

        public init()
        {
            training.steps = 3000
            training.learnsCameras = true
            training.adjustsCameras = true
            training.fade = 0.997
            training.depth = 0.5
        }

        /// Few cameras see anything that moves, so each frame is looked at more often than photos are: 3000 steps for 2 s of 4 cameras.
        public static let usualStepsPerFrame = 12.5, mostStepsPerFrame = 25.0

        /// More frames per second need more steps, or each would be looked at less often.
        public static func mostSteps(at frameRate: Double) -> Int
        {
            Int((Double(TrainingOptions.mostSteps) * max(frameRate / 30, 1)).rounded())
        }
    }
#endif
