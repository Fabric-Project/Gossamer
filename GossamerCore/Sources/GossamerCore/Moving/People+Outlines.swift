#if os(macOS) // Moving splats are only made on Macs.
    import MetalPerformanceShaders

    extension People
    {
        /// Masks of the people in a picture. Without any, there are no commands.
        struct Outlines
        {
            let outputs: [(masks: MTLBuffer, quality: MTLBuffer)], commands: MPSCommandBuffer?
        }
    }
#endif
