#if os(macOS) // Moving splats are only made on Macs.
    public enum MovieStep: Int, CaseIterable, Sendable { case findingCameras, preparing, training }
#endif
