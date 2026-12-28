#if os(macOS) // Moving splats are only made on Macs.
    extension MovieSet
    {
        /// What told when the movies start. `firstFrames` takes whoever filmed at their word: all cameras started together.
        public enum Clock: String, Sendable { case timecode, sound, firstFrames = "first frames" }
    }
#endif
