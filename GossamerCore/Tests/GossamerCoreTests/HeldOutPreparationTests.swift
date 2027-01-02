import AVFoundation
import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

/// A camera that is held out may tell nothing to what training starts from.
@Suite(.serialized) struct HeldOutPreparationTests
{
    private static let width = 320, height = 180, frames = 7, heldOut = 1

    private struct Start
    {
        let depths: [[DepthMap]], points: [MovingScene.Point], photos: Int, held: Int
    }

    @Test func whatIsHeldOutDoesntChangeTheStart() throws
    {
        // Filmed once, for the same pictures don't always make the same movie.
        let urls = try (0..<4).map { try Self.movie(camera: $0, noisy: false) }
        let noise = try Self.movie(camera: Self.heldOut, noisy: true)
        defer { (urls + [noise]).forEach { try? FileManager.default.removeItem(at: $0) } }
        let usual = try start(urls)
        let changed = try start(urls.enumerated().map { $0 == Self.heldOut ? noise : $1 })
        #expect(usual.held > 0 && usual.held == changed.held)
        #expect(usual.photos == 3 * Self.frames && changed.photos == usual.photos)
        #expect(usual.depths.allSatisfy { $0.count == 3 } && usual.points.count > 100)
        #expect(usual.depths.map { $0.map(\.values) } == changed.depths.map { $0.map(\.values) })
        #expect(usual.points.map(\.position) == changed.points.map(\.position))
        #expect(usual.points.map(\.time) == changed.points.map(\.time))
    }

    private func start(_ urls: [URL]) throws -> Start
    {
        let gpu = try GPU(device: MTLCreateSystemDefaultDevice()!)
        let tools = MoviePreparation.Tools(
            gpu: gpu, processor: try ImageProcessor(gpu: gpu), people: try People(gpu: gpu), moving: try MovingGPU(gpu: gpu))
        let movies = try MovieSet(urls, by: .firstFrames)
        let shots = (0..<4).map { Reconstruction.Shot(photo: $0, camera: Self.camera($0), distortion: Distortion()) }
        var random = SeededRandom(state: 1)
        let points = (0..<300).map { _ in
            ColmapScene.Point(
                position: [.random(in: -1.5...1.5, using: &random), .random(in: -0.8...0.8, using: &random), .random(in: 4...6, using: &random)],
                color: [128, 128, 128])
        }
        var found = Reconstruction(shots: shots, points: points, leftOut: [], medianError: 0)
        found.paths = shots.map { shot in
            CameraPath([0, 1].map { .init(seconds: $0, camera: shot.camera) })
        }
        let preparation = try MoviePreparation(
            movies, found, movies.stills(at: 0), [], holdOut: [Self.heldOut], settings: MovieSettings(), frameCount: Self.frames, frameRate: 30,
            tools: tools)
        try preparation.readFrames { _ in }
        let all = try preparation.comparePaths()
        return Start(depths: preparation.frameMaps, points: all, photos: preparation.photos.count, held: preparation.held.count)
    }

    private static func camera(_ number: Int) -> Camera
    {
        Camera(
            rotation: ([1, 0, 0], [0, 1, 0], [0, 0, 1]), translation: [0.45 - 0.3 * Float(number), 0, 0], focal: [300, 300], center: [160, 90],
            width: width, height: height)
    }

    /// A wall with a pattern 5 away, and a square in front of it that moves. Or only noise
    private static func movie(camera number: Int, noisy: Bool) throws -> URL
    {
        let url = FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString).mov")
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let input = AVAssetWriterInput(
            mediaType: .video, outputSettings: [AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: width, AVVideoHeightKey: height])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: nil)
        writer.add(input)
        writer.startWriting()
        writer.startSession(atSourceTime: .zero)
        for frame in 0..<30
        {
            while !input.isReadyForMoreMediaData
            {
                usleep(1000)
            }
            let time = CMTime(value: CMTimeValue(frame), timescale: 30)
            #expect(adaptor.append(try picture(frame, shift: number * 18, noisy: noisy), withPresentationTime: time))
        }
        input.markAsFinished()
        let done = DispatchSemaphore(value: 0)
        writer.finishWriting { done.signal() }
        done.wait()
        try #require(writer.status == .completed)
        return url
    }

    private static func picture(_ frame: Int, shift: Int, noisy: Bool) throws -> CVPixelBuffer
    {
        var made: CVPixelBuffer?
        CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, nil, &made)
        let buffer = try #require(made)
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        let bytes = try #require(CVPixelBufferGetBaseAddress(buffer)).assumingMemoryBound(to: UInt8.self)
        let row = CVPixelBufferGetBytesPerRow(buffer)
        var random = SeededRandom(state: UInt64(frame))
        for y in 0..<height
        {
            for x in 0..<width
            {
                let isSquare = abs(x + shift * 3 / 2 - 90 - frame * 12) < 25 && abs(y - 90) < 40
                let wall = UInt8(60 + 90 * (((x + shift) / 16 + y / 16) % 2) + (x + shift) % 16)
                let value = noisy ? UInt8.random(in: 0...255, using: &random) : isSquare ? 250 : wall
                for channel in 0..<4
                {
                    bytes[y * row + x * 4 + channel] = value
                }
            }
        }
        return buffer
    }
}
