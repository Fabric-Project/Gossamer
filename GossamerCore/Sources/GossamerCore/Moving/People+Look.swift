#if os(macOS) // Moving splats are only made on Macs.
    import MetalPerformanceShaders
    import MPSRTMPose

    extension People
    {
        /// What was asked about a picture
        struct Look
        {
            let views: [CGRect], requests: [RTMGraphRequest], embedding: MTLBuffer, commands: MPSCommandBuffer
        }
    }
#endif
