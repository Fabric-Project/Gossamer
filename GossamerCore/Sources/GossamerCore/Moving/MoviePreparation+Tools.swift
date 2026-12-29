#if os(macOS) // Moving splats are only made on Macs.
    extension MoviePreparation
    {
        struct Tools
        {
            let gpu: GPU, processor: ImageProcessor, people: People, moving: MovingGPU
        }
    }
#endif
