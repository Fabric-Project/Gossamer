#if os(macOS) // Moving splats are only made on Macs.
    public struct MovieProgress: Sendable
    {
        public var step: MovieStep
        /// Share of the step that is done.
        public var fraction: Double
        /// Seconds until the splat is done, as far as can be told.
        public var remaining: Double
    }
#endif
