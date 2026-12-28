import CoreGraphics
import CoreVideo
import Foundation
import GossamerTracking
import Metal
import Testing
import VideoToolbox
import simd
@testable import GossamerCore

@Suite struct PoseTrackerTests {
    private static let width = 960, height = 720

    /// A wall of blocks that moves 4 pixels to the left with every frame
    private static func wall(_ k: Int) -> CVPixelBuffer {
        var random = SeededRandom(state: 9), made: CVPixelBuffer?
        let across = 120, blocks = (0..<across * 60).map { _ in UInt8.random(in: 30...220, using: &random) }
        CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, [kCVPixelBufferIOSurfacePropertiesKey: [:], kCVPixelBufferMetalCompatibilityKey: true] as CFDictionary, &made)
        CVPixelBufferLockBaseAddress(made!, [])
        defer { CVPixelBufferUnlockBaseAddress(made!, []) }
        for y in 0..<height {
            let row = (CVPixelBufferGetBaseAddressOfPlane(made!, 0)! + y * CVPixelBufferGetBytesPerRowOfPlane(made!, 0)).assumingMemoryBound(to: UInt8.self)
            for x in 0..<width { row[x] = blocks[y / 14 * across + (x + 4 * k) / 14] }
        }
        memset(CVPixelBufferGetBaseAddressOfPlane(made!, 1), 128, CVPixelBufferGetBytesPerRowOfPlane(made!, 1) * height / 2)
        return made!
    }
    /// A phone that isn't turned
    private static let motion = (0..<400).map { MotionSample(time: Double($0) / 100, turning: .zero, acceleration: .zero, gravity: [0, 0, -1], attitude: [0, 0, 0, 1]) }

    @Test func followsAPhoneThatSlidesAlongAWall() throws {
        var tracker = PoseTracker()
        let found = try (0..<40).map { k in
            let pose = tracker.add(Self.wall(k), seconds: Double(k) / 30, focal: [700, 700], center: [480, 360], Self.motion)
            return try #require(pose)
        }
        #expect(found.allSatisfy { $0.stretch == 0 } && found.dropFirst(2).allSatisfy { $0.support > 40 }, "\(found.map(\.support))")
        // What is seen first counts as 1.5 away, so 4 pixels are 1.5 * 4 / 700.
        let way = found.last!.place - found[0].place, truth: Float = 39 * 4 * 1.5 / 700
        #expect(abs(simd_length(way) / truth - 1) < 0.05, "\(simd_length(way)) \(truth)")
        for (k, pose) in found.enumerated() { #expect(simd_distance(pose.place - found[0].place, way * Float(k) / 39) < 0.02 * truth) }
    }

    /// The camera's own pictures are compressed so that only the GPU can read them.
    @Test(arguments: [false, true]) func findsTheSameWhileFilming(isCompressed: Bool) async throws {
        let follower = try PoseFollower(device: try #require(MTLCreateSystemDefaultDevice())), found = Found()
        var tracker = PoseTracker(), truth: [PoseSample] = [], transfer: VTPixelTransferSession?
        VTPixelTransferSessionCreate(allocator: nil, pixelTransferSessionOut: &transfer)
        for k in 0..<20 {
            let wall = Self.wall(k), seconds = Double(k) / 30
            if let pose = tracker.add(wall, seconds: seconds, focal: [700, 700], center: [480, 360], Self.motion) { truth.append(pose) }
            var pixels = wall
            if isCompressed {
                var made: CVPixelBuffer?
                CVPixelBufferCreate(nil, Self.width, Self.height, kCVPixelFormatType_Lossless_420YpCbCr8BiPlanarVideoRange, [kCVPixelBufferIOSurfacePropertiesKey: [:], kCVPixelBufferMetalCompatibilityKey: true] as CFDictionary, &made)
                pixels = try #require(made)
                #expect(VTPixelTransferSessionTransferImage(transfer!, from: wall, to: pixels) == noErr)
            }
            follower.follow(pixels, seconds: seconds, focal: [700, 700], center: [480, 360], Self.motion) { found.add($0) }
            follower.finish() // So that it leaves out none
        }
        #expect(found.all.count == 20 && truth.count == 20)
        for (a, b) in zip(found.all, truth) { #expect(a.time == b.time && simd_distance(a.place, b.place) < 0.003 && a.stretch == b.stretch, "\(a.place) \(b.place)") }
    }

    private final class Found: @unchecked Sendable {
        private let lock = NSLock()
        private var samples: [PoseSample] = []
        var all: [PoseSample] { lock.withLock { samples } }
        func add(_ sample: PoseSample) { lock.withLock { samples.append(sample) } }
    }

    @Test func putsWhatLidarSawInFrontOfTheCamera() throws {
        let camera = Camera(focal: [800, 800], center: [480, 640], width: 960, height: 1280), near = 0.5 as Float
        // Too near on the left, 2 m away on the right
        let map = DepthPicture(time: .zero, width: 240, height: 320, meters: (0..<240 * 320).map { $0 % 240 < 120 ? near : 2 })
        let context = try #require(CGContext(data: nil, width: 24, height: 32, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        context.setFillColor(CGColor(srgbRed: 1, green: 0, blue: 0, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: 24, height: 16)) // The lower half, for y goes up here
        let points = PreviewScene.cloud(map, try #require(context.makeImage()), camera, perMeter: 3)
        #expect(!points.isEmpty && points.allSatisfy { abs($0.position.z - 6) < 1e-4 && $0.position.x > 0 })
        #expect(points.filter { $0.position.y > 0.2 }.allSatisfy { $0.color.x > 200 } && points.filter { $0.position.y < -0.2 }.allSatisfy { $0.color.x < 50 })
    }
}
