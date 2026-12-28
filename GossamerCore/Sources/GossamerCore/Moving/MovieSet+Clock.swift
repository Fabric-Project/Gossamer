#if os(macOS) // Moving splats are only made on Macs.
    extension MovieSet
    {
        /// What told when the movies start.
        public enum Clock: Sendable { case timecode, sound }
    }
#endif
