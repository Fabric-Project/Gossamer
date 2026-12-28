#if os(macOS) // Moving splats are only made on Macs.
    import CoreGraphics
    import Metal
    import MetalPerformanceShaders
    import MPSEfficientTAM
    import MPSRTMPose
    import simd

    /// Finds people in pictures. They need no empty room to compare with, which people who hardly move spoil.
    ///
    /// RTMDet says roughly where each person is, and EfficientTAM which pixels are theirs. Both run on the GPU, several pictures at once.
    final class People
    {
        typealias Picture = (pixels: MTLBuffer, width: Int, height: Int)

        private static let atOnce = 16, side = EfficientTAMPromptDecoder.maskWidth, maskLength = side * side
        /// Boxes with a lower score, and masks that EfficientTAM trusts less, are mostly not people.
        private static let leastScore: Float = 0.35, leastQuality: Float = 0.75
        private let device: MTLDevice, queue: MTLCommandQueue
        private let detector: RTMDetMPSGraph, encoder: EfficientTAMImageEncoder, decoder: EfficientTAMPromptDecoder
        private let shrinking, joining: MTLComputePipelineState

        init(gpu: GPU) throws
        {
            guard let queue = gpu.device.makeCommandQueue() else
            {
                throw GossamerError.gpu("no command queue")
            }
            device = gpu.device
            self.queue = queue
            detector = try RTMDetMPSGraph(model: .person, computeUnits: .gpuOnly, commandQueue: queue)
            encoder = try EfficientTAMImageEncoder(commandQueue: queue, computeUnits: .gpuOnly)
            decoder = try EfficientTAMPromptDecoder(promptCount: 2, commandQueue: queue, computeUnits: .gpuOnly)
            shrinking = try gpu.pipeline("shrinkForMasks", in: "People")
            joining = try gpu.pipeline("joinMasks", in: "People")
        }

        /// For each picture, 1 where somebody is, or nil if nobody is.
        func masks(_ pictures: [Picture]) throws -> [MTLBuffer?]
        {
            try stride(from: 0, to: pictures.count, by: Self.atOnce).flatMap { from in
                try autoreleasepool { try some(Array(pictures[from..<min(from + Self.atOnce, pictures.count)])) }
            }
        }

        private func some(_ pictures: [Picture]) throws -> [MTLBuffer?]
        {
            let seen = try pictures.map { try look($0) }
            let guesses = try seen.map { try outline($0) }
            let joined = try zip(pictures, guesses).map { try join($0, $1) }
            return try joined.map { one in
                guard let one else
                {
                    return nil
                }
                try wait(one.commands)
                return one.any.contents().load(as: UInt32.self) != 0 ? one.mask : nil
            }
        }

        // MARK: What a picture shows, and boxes

        private func look(_ picture: Picture) throws -> Look
        {
            let input = try makeBuffer(encoder.inputBufferLength)
            let embedding = try makeBuffer(encoder.outputBufferLength)
            let views = Self.views(picture.width, picture.height)
            let requests = try views.map { _ in try detector.makeRequest() }
            let commands = try submit { commands in
                let texture = try copy(picture, commands)
                for (view, request) in zip(views, requests)
                {
                    let region: SIMD4 = [Float(view.minX), Float(view.minY), Float(view.width), Float(view.height)]
                    try detector.encode(texture: texture, regionOfInterest: region, request: request, commandBuffer: commands)
                }
                try shrink(picture, to: input, commands)
                _ = try encoder.encode(inputBuffer: input, outputBuffer: embedding, commandBuffer: commands)
            }
            return Look(views: views, requests: requests, embedding: embedding, commands: commands)
        }

        private func shrink(_ picture: Picture, to input: MTLBuffer, _ commands: MTLCommandBuffer) throws
        {
            try commands.compute { compute in
                var size = SIMD2(UInt32(picture.width), UInt32(picture.height))
                var side = UInt32(EfficientTAMImageEncoder.inputWidth)
                compute.set(shrinking, [0: picture.pixels, 1: input])
                compute.setBytes(&size, length: 8, index: 2)
                compute.setBytes(&side, length: 4, index: 3)
                compute.dispatchThreads(
                    MTLSize(width: Int(side), height: Int(side), depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            }
        }

        private func boxes(_ look: Look) -> [CGRect]
        {
            let all = zip(look.views, look.requests).flatMap { view, request in
                let found = request.readOutputs()
                let people = RTMDetDecoder.decode(
                    perLevelScores: Array(found[0..<3]), perLevelBoxDistances: Array(found[3..<6]), levelSizes: detector.levelSizes,
                    scoreThreshold: Self.leastScore)
                return people.map { (box: Self.box($0.rect, in: view), score: $0.confidence) }
            }
            return Self.distinct(all)
        }

        private static func box(_ rect: CGRect, in view: CGRect) -> CGRect
        {
            CGRect(
                x: view.minX + rect.minX * view.width, y: view.minY + rect.minY * view.height, width: rect.width * view.width,
                height: rect.height * view.height)
        }

        // MARK: A mask per box

        private func outline(_ look: Look) throws -> Outlines
        {
            try wait(look.commands)
            let boxes = boxes(look)
            let outputs = try boxes.map { _ in
                (masks: try makeBuffer(decoder.maskLogitsBufferLength), quality: try makeBuffer(decoder.iouPredictionsBufferLength))
            }
            guard !boxes.isEmpty else
            {
                return Outlines(outputs: outputs, commands: nil)
            }
            let commands = try submit { commands in
                for (box, output) in zip(boxes, outputs)
                {
                    let corners = [
                        Self.prompt(box.minX, box.maxY, .topLeftBoxCorner), Self.prompt(box.maxX, box.minY, .bottomRightBoxCorner)
                    ]
                    let prompt = try decoder.makePromptBuffers(corners)
                    _ = try decoder.encode(
                        imageEmbeddingBuffer: look.embedding, promptCoordinatesBuffer: prompt.coordinates,
                        promptLabelsBuffer: prompt.labels, maskLogitsBuffer: output.masks, iouPredictionsBuffer: output.quality,
                        commandBuffer: commands)
                }
            }
            return Outlines(outputs: outputs, commands: commands)
        }

        /// From the bottom left to the top left
        private static func prompt(_ x: CGFloat, _ y: CGFloat, _ corner: EfficientTAMPromptLabel) -> EfficientTAMPrompt
        {
            let side = Float(EfficientTAMImageEncoder.inputWidth)
            return EfficientTAMPrompt(x: simd_clamp(Float(x), 0, 1) * side, y: simd_clamp(Float(1 - y), 0, 1) * side, label: corner)
        }

        // MARK: Everybody together

        private func join(_ picture: Picture, _ outlines: Outlines) throws -> Joined?
        {
            guard let commands = outlines.commands else
            {
                return nil
            }
            try wait(commands)
            let good = outlines.outputs.compactMap { output -> UnsafeRawPointer? in
                let quality = output.quality.array(of: Float.self, count: EfficientTAMPromptDecoder.maskCount)
                let best = quality.indices.max { quality[$0] < quality[$1] }!
                return quality[best] < Self.leastQuality ? nil : UnsafeRawPointer(output.masks.contents()) + best * Self.maskLength * 4
            }
            return good.isEmpty ? nil : try join(picture, good)
        }

        /// In the picture's size
        private func join(_ picture: Picture, _ good: [UnsafeRawPointer]) throws -> Joined
        {
            let masks = try makeBuffer(good.count * Self.maskLength * 4)
            let result = try makeBuffer(picture.width * picture.height)
            let any = try makeBuffer(4)
            any.contents().storeBytes(of: 0, as: UInt32.self)
            for (k, one) in good.enumerated()
            {
                (masks.contents() + k * Self.maskLength * 4).copyMemory(from: one, byteCount: Self.maskLength * 4)
            }
            let commands = try submit { commands in
                try commands.compute { compute in
                    var size = SIMD2(UInt32(picture.width), UInt32(picture.height))
                    var side = UInt32(Self.side)
                    var count = UInt32(good.count)
                    compute.set(joining, [0: masks, 1: result, 5: any])
                    compute.setBytes(&size, length: 8, index: 2)
                    compute.setBytes(&side, length: 4, index: 3)
                    compute.setBytes(&count, length: 4, index: 4)
                    compute.dispatchThreads(
                        MTLSize(width: picture.width, height: picture.height, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
                }
            }
            return Joined(mask: result, commands: commands, any: any)
        }

        /// Squares as large as fit, that together cover the picture and overlap by about a third: RTMDet sees squares, and misses many people in
        /// a whole picture. In shares of the picture, from the bottom left.
        static func views(_ width: Int, _ height: Int) -> [CGRect]
        {
            let (long, short) = (Double(max(width, height)), Double(min(width, height)))
            let side = short / long
            let count = max(1, Int((2 * long / short - 1).rounded(.up)))
            return (0..<count).map { k in
                let from = count == 1 ? 0 : (1 - side) * Double(k) / Double(count - 1)
                let length = count == 1 ? 1 : side
                return width >= height ? CGRect(x: from, y: 0, width: length, height: 1) : CGRect(x: 0, y: from, width: 1, height: length)
            }
        }

        /// Without boxes that nearly match one with a higher score.
        static func distinct(_ boxes: [(box: CGRect, score: Float)]) -> [CGRect]
        {
            var kept: [CGRect] = []
            for (box, _) in boxes.sorted(by: { $0.score > $1.score })
            {
                func area(_ r: CGRect) -> CGFloat
                {
                    r.isNull ? 0 : r.width * r.height
                }
                if kept.allSatisfy({
                    let both = area($0.intersection(box))
                    return both < 0.7 * (area($0) + area(box) - both)
                })
                {
                    kept.append(box)
                }
            }
            return kept
        }

        private func copy(_ picture: Picture, _ commands: MTLCommandBuffer) throws -> MTLTexture
        {
            let shape = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba8Unorm, width: picture.width, height: picture.height, mipmapped: false)
            shape.storageMode = .private
            guard let texture = device.makeTexture(descriptor: shape), let blit = commands.makeBlitCommandEncoder() else
            {
                throw GossamerError.gpu("not enough memory to find people")
            }
            blit.copy(
                from: picture.pixels, sourceOffset: 0, sourceBytesPerRow: picture.width * 4,
                sourceBytesPerImage: picture.width * picture.height * 4,
                sourceSize: MTLSize(width: picture.width, height: picture.height, depth: 1), to: texture, destinationSlice: 0,
                destinationLevel: 0, destinationOrigin: MTLOrigin())
            blit.endEncoding()
            return texture
        }

        private func makeBuffer(_ length: Int) throws -> MTLBuffer
        {
            guard let buffer = device.makeBuffer(length: length, options: .storageModeShared) else
            {
                throw GossamerError.gpu("not enough memory to find people")
            }
            return buffer
        }

        private func submit(_ encode: (MPSCommandBuffer) throws -> Void) throws -> MPSCommandBuffer
        {
            try Interruption.check()
            let commands = MPSCommandBuffer(from: queue)
            try encode(commands)
            commands.commit()
            return commands
        }

        private func wait(_ commands: MPSCommandBuffer) throws
        {
            commands.waitUntilCompleted()
            if let error = commands.error
            {
                throw GossamerError.gpu("finding people: \(error.localizedDescription)")
            }
        }
    }
#endif
