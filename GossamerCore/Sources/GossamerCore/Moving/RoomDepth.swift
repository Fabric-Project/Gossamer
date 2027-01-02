#if os(macOS) // Moving splats are only made on Macs.
    import Metal
    import MPSDepthAnything3
    import simd

    /// Depth of everything that several cameras see, from all their pictures together and with their places known (Depth Anything 3), so
    /// that it agrees between them. 756 pixels take longer than the authors' 504, but cameras agree better.
    /// Multiplying in 16 bits changes depth by 0.03%, far less than cameras disagree, and saves a fifth of the time.
    final class RoomDepth
    {
        private let queue: MTLCommandQueue, variant: DepthAnything3Variant, longestSide: Int
        /// One for each count, width and height so far
        private var models: [SIMD3<Int>: DepthAnything3MPSGraph] = [:]

        init(device: MTLDevice, variant: DepthAnything3Variant = .base, longestSide: Int = 756) throws
        {
            guard let queue = device.makeCommandQueue() else
            {
                throw GossamerError.gpu("no command queue")
            }
            self.queue = queue
            self.variant = variant
            self.longestSide = longestSide
        }

        /// The size at which it sees pictures of this shape
        func inputSize(width: Int, height: Int) -> (width: Int, height: Int)
        {
            DepthAnything3MPSGraph.inputSize(width: width, height: height, longestSide: longestSide)
        }

        /// Depth per pixel for each picture, in the units of the cameras. Pictures must have an `inputSize`. Only those of the same shape see each other.
        func predict(_ views: [(picture: PixelImage, camera: Camera)]) throws -> [[Float]]
        {
            var result = [[Float]](repeating: [], count: views.count)
            for (shape, group) in Dictionary(grouping: views.indices, by: { SIMD2(views[$0].picture.width, views[$0].picture.height) })
                .sorted(by: { $0.value[0] < $1.value[0] })
            {
                try Interruption.check()
                try autoreleasepool {
                    let key = SIMD3(group.count, shape.x, shape.y)
                    let model =
                        try models[key]
                        ?? DepthAnything3MPSGraph(
                            variant: variant, viewCount: key.x, inputWidth: key.y, inputHeight: key.z, usesKnownCameras: true,
                            precision: .mixedFloat16, commandQueue: queue)
                    models[key] = model
                    let count = shape.x * shape.y
                    var rgb = [Float](repeating: 0, count: group.count * count * 3)
                    for (k, i) in group.enumerated()
                    {
                        let pixels = views[i].picture.pixels.contents().assumingMemoryBound(to: SIMD4<UInt8>.self)
                        for p in 0..<count
                        {
                            for c in 0..<3
                            {
                                rgb[(k * count + p) * 3 + c] = Float(pixels[p][c]) / 255
                            }
                        }
                    }
                    let found = try model.run(rgb: rgb, cameras: group.map { Self.convert(views[$0].camera) })
                    // How the authors match depth to the cameras. Not defined for a lone camera.
                    let scale = found.alignment ?? 1
                    for (k, i) in group.enumerated()
                    {
                        result[i] = found.depth[k * count..<(k + 1) * count].map { $0 * scale }
                    }
                }
            }
            return result
        }

        private static func convert(_ camera: Camera) -> DepthAnything3Camera
        {
            let r = camera.rotation
            let rows = [r.0, r.1, r.2].map { SIMD3<Double>($0) }
            return DepthAnything3Camera(
                rotation: simd_double3x3(rows: rows), translation: SIMD3<Double>(camera.translation),
                focal: SIMD2(Double(camera.focal.x) / Double(camera.width), Double(camera.focal.y) / Double(camera.height)))
        }
    }
#endif
