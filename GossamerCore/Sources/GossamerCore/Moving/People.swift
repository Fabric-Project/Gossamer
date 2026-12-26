import CoreGraphics
import Metal
import MetalPerformanceShaders
import MPSEfficientTAM
import MPSRTMPose
import simd

/// Finds people in pictures. They need no empty room to compare with, which people who hardly move spoil.
///
/// RTMDet says roughly where each person is, and EfficientTAM which pixels are theirs. Both run on the GPU, several pictures at once.
final class People {
    typealias Picture = (pixels: MTLBuffer, width: Int, height: Int)

    private static let atOnce = 16, side = EfficientTAMPromptDecoder.maskWidth, maskLength = side * side
    /// Boxes with a lower score, and masks that EfficientTAM trusts less, are mostly not people.
    private static let leastScore: Float = 0.35, leastQuality: Float = 0.75
    private let device: MTLDevice, queue: MTLCommandQueue
    private let detector: RTMDetMPSGraph, encoder: EfficientTAMImageEncoder, decoder: EfficientTAMPromptDecoder
    private let shrink, join: MTLComputePipelineState

    init(gpu: GPU) throws {
        guard let queue = gpu.device.makeCommandQueue() else { throw GossamerError.gpu("no command queue") }
        (device, self.queue) = (gpu.device, queue)
        detector = try RTMDetMPSGraph(model: .person, computeUnits: .gpuOnly, commandQueue: queue)
        encoder = try EfficientTAMImageEncoder(commandQueue: queue, computeUnits: .gpuOnly)
        decoder = try EfficientTAMPromptDecoder(promptCount: 2, commandQueue: queue, computeUnits: .gpuOnly)
        shrink = try gpu.pipeline("shrinkForMasks", in: "People")
        join = try gpu.pipeline("joinMasks", in: "People")
    }

    /// For each picture, 1 where somebody is, or nil if nobody is.
    func masks(_ pictures: [Picture]) throws -> [[UInt8]?] {
        try stride(from: 0, to: pictures.count, by: Self.atOnce).flatMap { from in
            try autoreleasepool { try some(Array(pictures[from..<min(from + Self.atOnce, pictures.count)])) }
        }
    }

    private func some(_ pictures: [Picture]) throws -> [[UInt8]?] {
        // What each picture shows, and boxes
        let seen = try pictures.map { picture in
            let input = try makeBuffer(encoder.inputBufferLength), embedding = try makeBuffer(encoder.outputBufferLength)
            let views = Self.views(picture.width, picture.height), requests = try views.map { _ in try detector.makeRequest() }
            let commands = try submit { commands in
                let texture = try copy(picture, commands)
                for (view, request) in zip(views, requests) {
                    try detector.encode(texture: texture, regionOfInterest: [Float(view.minX), Float(view.minY), Float(view.width), Float(view.height)], request: request, commandBuffer: commands)
                }
                try commands.compute { e in
                    var size = SIMD2(UInt32(picture.width), UInt32(picture.height)), side = UInt32(EfficientTAMImageEncoder.inputWidth)
                    e.set(shrink, [0: picture.pixels, 1: input])
                    e.setBytes(&size, length: 8, index: 2)
                    e.setBytes(&side, length: 4, index: 3)
                    e.dispatchThreads(MTLSize(width: Int(side), height: Int(side), depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                }
                _ = try encoder.encode(inputBuffer: input, outputBuffer: embedding, commandBuffer: commands)
            }
            return (views, requests, embedding, commands)
        }
        // A mask per box
        let guesses = try seen.map { views, requests, embedding, commands in
            try wait(commands)
            let boxes = Self.distinct(zip(views, requests).flatMap { view, request in
                let found = request.readOutputs()
                return RTMDetDecoder.decode(perLevelScores: Array(found[0..<3]), perLevelBoxDistances: Array(found[3..<6]), levelSizes: detector.levelSizes, scoreThreshold: Self.leastScore).map {
                    (CGRect(x: view.minX + $0.rect.minX * view.width, y: view.minY + $0.rect.minY * view.height, width: $0.rect.width * view.width, height: $0.rect.height * view.height), $0.confidence)
                }
            })
            let outputs = try boxes.map { _ in (masks: try makeBuffer(decoder.maskLogitsBufferLength), quality: try makeBuffer(decoder.iouPredictionsBufferLength)) }
            let decoding = boxes.isEmpty ? nil : try submit { commands in
                for (box, output) in zip(boxes, outputs) {
                    // From the bottom left to the top left
                    func at(_ x: CGFloat, _ y: CGFloat, _ corner: EfficientTAMPromptLabel) -> EfficientTAMPrompt {
                        let side = Float(EfficientTAMImageEncoder.inputWidth)
                        return EfficientTAMPrompt(x: simd_clamp(Float(x), 0, 1) * side, y: simd_clamp(Float(1 - y), 0, 1) * side, label: corner)
                    }
                    let prompt = try decoder.makePromptBuffers([at(box.minX, box.maxY, .topLeftBoxCorner), at(box.maxX, box.minY, .bottomRightBoxCorner)])
                    _ = try decoder.encode(imageEmbeddingBuffer: embedding, promptCoordinatesBuffer: prompt.coordinates, promptLabelsBuffer: prompt.labels,
                                           maskLogitsBuffer: output.masks, iouPredictionsBuffer: output.quality, commandBuffer: commands)
                }
            }
            return (outputs, decoding)
        }
        // Everybody together, in the picture's size
        let joined = try zip(pictures, guesses).map { picture, guess -> (MTLBuffer, MPSCommandBuffer)? in
            guard let decoding = guess.1 else { return nil }
            try wait(decoding)
            let good = guess.0.compactMap { output -> UnsafeRawPointer? in
                let quality = output.quality.array(of: Float.self, count: EfficientTAMPromptDecoder.maskCount), best = quality.indices.max { quality[$0] < quality[$1] }!
                return quality[best] < Self.leastQuality ? nil : UnsafeRawPointer(output.masks.contents()) + best * Self.maskLength * 4
            }
            if good.isEmpty { return nil }
            let masks = try makeBuffer(good.count * Self.maskLength * 4), result = try makeBuffer(picture.width * picture.height)
            for (k, one) in good.enumerated() { (masks.contents() + k * Self.maskLength * 4).copyMemory(from: one, byteCount: Self.maskLength * 4) }
            return (result, try submit { commands in
                try commands.compute { e in
                    var size = SIMD2(UInt32(picture.width), UInt32(picture.height)), side = UInt32(Self.side), count = UInt32(good.count)
                    e.set(join, [0: masks, 1: result])
                    e.setBytes(&size, length: 8, index: 2)
                    e.setBytes(&side, length: 4, index: 3)
                    e.setBytes(&count, length: 4, index: 4)
                    e.dispatchThreads(MTLSize(width: picture.width, height: picture.height, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
                }
            })
        }
        return try zip(pictures, joined).map { picture, one in
            guard let one else { return nil }
            try wait(one.1)
            let mask = one.0.array(of: UInt8.self, count: picture.width * picture.height)
            return mask.contains(1) ? mask : nil
        }
    }

    /// Squares as large as fit, that together cover the picture and overlap by about a third: RTMDet sees squares, and misses many people in
    /// a whole picture. In shares of the picture, from the bottom left.
    static func views(_ width: Int, _ height: Int) -> [CGRect] {
        let (long, short) = (Double(max(width, height)), Double(min(width, height))), side = short / long
        let count = max(1, Int((2 * long / short - 1).rounded(.up)))
        return (0..<count).map { k in
            let from = count == 1 ? 0 : (1 - side) * Double(k) / Double(count - 1), length = count == 1 ? 1 : side
            return width >= height ? CGRect(x: from, y: 0, width: length, height: 1) : CGRect(x: 0, y: from, width: 1, height: length)
        }
    }

    /// Without boxes that nearly match one with a higher score.
    static func distinct(_ boxes: [(box: CGRect, score: Float)]) -> [CGRect] {
        var kept: [CGRect] = []
        for (box, _) in boxes.sorted(by: { $0.score > $1.score }) {
            func area(_ r: CGRect) -> CGFloat { r.isNull ? 0 : r.width * r.height }
            if kept.allSatisfy({ let both = area($0.intersection(box)); return both < 0.7 * (area($0) + area(box) - both) }) { kept.append(box) }
        }
        return kept
    }

    private func copy(_ picture: Picture, _ commands: MTLCommandBuffer) throws -> MTLTexture {
        let shape = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: picture.width, height: picture.height, mipmapped: false)
        shape.storageMode = .private
        guard let texture = device.makeTexture(descriptor: shape), let blit = commands.makeBlitCommandEncoder() else { throw GossamerError.gpu("not enough memory to find people") }
        blit.copy(from: picture.pixels, sourceOffset: 0, sourceBytesPerRow: picture.width * 4, sourceBytesPerImage: picture.width * picture.height * 4,
                  sourceSize: MTLSize(width: picture.width, height: picture.height, depth: 1), to: texture, destinationSlice: 0, destinationLevel: 0, destinationOrigin: MTLOrigin())
        blit.endEncoding()
        return texture
    }

    private func makeBuffer(_ length: Int) throws -> MTLBuffer {
        guard let buffer = device.makeBuffer(length: length, options: .storageModeShared) else { throw GossamerError.gpu("not enough memory to find people") }
        return buffer
    }

    private func submit(_ encode: (MPSCommandBuffer) throws -> Void) throws -> MPSCommandBuffer {
        try Interruption.check()
        let commands = MPSCommandBuffer(from: queue)
        try encode(commands)
        commands.commit()
        return commands
    }

    private func wait(_ commands: MPSCommandBuffer) throws {
        commands.waitUntilCompleted()
        if let error = commands.error { throw GossamerError.gpu("finding people: \(error.localizedDescription)") }
    }

    /// Prepares pictures of one camera so that the middle value of each pixel is the room's: where somebody is, it is made black and white in turns.
    /// Changes `pixels`, RGBA. Returns 1 where the room is hardly ever seen, whose pixels stay as they are.
    static func remove(_ masks: [[UInt8]?], from pixels: [MTLBuffer]) -> [UInt8] {
        let count = pixels[0].length / 4, needed = max(2, pixels.count / 10), chunks = 64
        var hidden = [UInt8](repeating: 0, count: count)
        nonisolated(unsafe) let values = pixels.map { $0.contents().assumingMemoryBound(to: UInt32.self) }
        hidden.withUnsafeMutableBufferPointer { hidden in
            nonisolated(unsafe) let hidden = hidden
            DispatchQueue.concurrentPerform(iterations: chunks) { chunk in
                for i in count * chunk / chunks..<count * (chunk + 1) / chunks {
                    var covered = 0
                    for case let mask? in masks where mask[i] == 1 { covered += 1 }
                    if covered == 0 { continue }
                    if masks.count - covered < needed { hidden[i] = 1; continue }
                    var isWhite = false
                    for (k, mask) in masks.enumerated() where mask?[i] == 1 { values[k][i] = isWhite ? .max : 0; isWhite.toggle() }
                }
            }
        }
        return hidden
    }
}
