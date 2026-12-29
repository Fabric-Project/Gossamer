#if os(macOS) // Moving splats are only made on Macs.
    import MetalPerformanceShaders

    extension People
    {
        /// One mask for everybody in a picture
        struct Joined
        {
            let mask: MTLBuffer, commands: MPSCommandBuffer
            /// Not 0 if there is anybody
            let any: MTLBuffer
        }
    }
#endif
