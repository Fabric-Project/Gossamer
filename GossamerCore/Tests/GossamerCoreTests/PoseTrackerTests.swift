import CoreGraphics
import CoreVideo
import Foundation
import GossamerTracking
import Metal
import Testing
import VideoToolbox
import simd

@testable import GossamerCore

@Suite struct PoseTrackerTests
{
    private static let width = 960, height = 720

    /// A wall of blocks that moves 4 pixels to the left with every frame
    private static func wall(_ k: Int) -> CVPixelBuffer
    {
        var random = SeededRandom(state: 9)
        var made: CVPixelBuffer?
        let across = 120
        let blocks = (0..<across * 60).map { _ in UInt8.random(in: 30...220, using: &random) }
        CVPixelBufferCreate(
            nil, width, height, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
            [kCVPixelBufferIOSurfacePropertiesKey: [:], kCVPixelBufferMetalCompatibilityKey: true] as CFDictionary, &made)
        CVPixelBufferLockBaseAddress(made!, [])
        defer { CVPixelBufferUnlockBaseAddress(made!, []) }
        for y in 0..<height
        {
            let row = (CVPixelBufferGetBaseAddressOfPlane(made!, 0)! + y * CVPixelBufferGetBytesPerRowOfPlane(made!, 0))
                .assumingMemoryBound(to: UInt8.self)
            for x in 0..<width
            {
                row[x] = blocks[y / 14 * across + (x + 4 * k) / 14]
            }
        }
        memset(CVPixelBufferGetBaseAddressOfPlane(made!, 1), 128, CVPixelBufferGetBytesPerRowOfPlane(made!, 1) * height / 2)
        return made!
    }
    /// A phone that isn't turned
    private static let motion = (0..<400).map {
        MotionSample(time: Double($0) / 100, turning: .zero, acceleration: .zero, gravity: [0, 0, -1], attitude: [0, 0, 0, 1])
    }

    @Test func followsAPhoneThatSlidesAlongAWall() throws
    {
        var tracker = PoseTracker()
        let found = try (0..<40).map { k in
            let pose = tracker.add(Self.wall(k), seconds: Double(k) / 30, focal: [700, 700], center: [480, 360], Self.motion)
            return try #require(pose)
        }
        #expect(found.allSatisfy { $0.stretch == 0 } && found.dropFirst(2).allSatisfy { $0.support > 40 }, "\(found.map(\.support))")
        // What is seen first counts as 1.5 away, so 4 pixels are 1.5 * 4 / 700.
        let way = found.last!.place - found[0].place
        let truth: Float = 39 * 4 * 1.5 / 700
        #expect(abs(simd_length(way) / truth - 1) < 0.05, "\(simd_length(way)) \(truth)")
        for (k, pose) in found.enumerated()
        {
            #expect(simd_distance(pose.place - found[0].place, way * Float(k) / 39) < 0.02 * truth)
        }
    }

    /// The camera's own pictures are compressed so that only the GPU can read them.
    @Test(arguments: [false, true]) func findsTheSameWhileFilming(isCompressed: Bool) async throws
    {
        let follower = try PoseFollower(device: try #require(MTLCreateSystemDefaultDevice()))
        let found = Found()
        var tracker = PoseTracker()
        var truth: [PoseSample] = []
        var transfer: VTPixelTransferSession?
        VTPixelTransferSessionCreate(allocator: nil, pixelTransferSessionOut: &transfer)
        for k in 0..<20
        {
            let wall = Self.wall(k)
            let seconds = Double(k) / 30
            if let pose = tracker.add(wall, seconds: seconds, focal: [700, 700], center: [480, 360], Self.motion)
            {
                truth.append(pose)
            }
            var pixels = wall
            if isCompressed
            {
                var made: CVPixelBuffer?
                CVPixelBufferCreate(
                    nil, Self.width, Self.height, kCVPixelFormatType_Lossless_420YpCbCr8BiPlanarVideoRange,
                    [kCVPixelBufferIOSurfacePropertiesKey: [:], kCVPixelBufferMetalCompatibilityKey: true] as CFDictionary, &made)
                pixels = try #require(made)
                #expect(VTPixelTransferSessionTransferImage(transfer!, from: wall, to: pixels) == noErr)
            }
            follower.follow(pixels, seconds: seconds, focal: [700, 700], center: [480, 360], Self.motion) { found.add($0) }
            follower.finish() // So that it leaves out none
        }
        #expect(found.all.count == 20 && truth.count == 20)
        for (a, b) in zip(found.all, truth)
        {
            #expect(a.time == b.time && simd_distance(a.place, b.place) < 0.003 && a.stretch == b.stretch, "\(a.place) \(b.place)")
        }
    }

    /// A phone may stop filming while the GPU still works on the last frame.
    @Test func mayGoAwayWhileAFrameIsUnderWay() throws
    {
        let device = try #require(MTLCreateSystemDefaultDevice())
        nonisolated(unsafe) let wall = Self.wall(0)
        try concurrentMap(400) { k in
            let follower = try PoseFollower(device: device)
            follower.follow(wall, seconds: 0, focal: [700, 700], center: [480, 360], Self.motion) { _ in }
            if k % 2 == 0
            {
                follower.finish()
            }
        }
    }

    /// iOS may hand over depth before its frame, or some frames later. In both cases it tells how large a unit is.
    @Test(arguments: [0, 1, 3]) func learnsMetersFromDepth(thatIsLate late: Int) throws
    {
        let follower = try PoseFollower(device: try #require(MTLCreateSystemDefaultDevice()))
        let found = Found()
        var made: CVPixelBuffer?
        CVPixelBufferCreate(nil, 320, 240, kCVPixelFormatType_DepthFloat16, nil, &made)
        let depth = try #require(made)
        CVPixelBufferLockBaseAddress(depth, [])
        for y in 0..<240
        { // The wall is 3 m away, and most corners count as 1.5 units.
            let row = (CVPixelBufferGetBaseAddress(depth)! + y * CVPixelBufferGetBytesPerRow(depth)).assumingMemoryBound(to: UInt16.self)
            for x in 0..<320
            {
                row[x] = Float16(3).bitPattern
            }
        }
        CVPixelBufferUnlockBaseAddress(depth, [])
        for k in 0..<20
        {
            if k >= late
            {
                follower.measured(depth, seconds: Double(k - late) / 30)
            }
            follower.follow(Self.wall(k), seconds: Double(k) / 30, focal: [700, 700], center: [480, 360], Self.motion) { found.add($0) }
            follower.finish()
        }
        let scale = try #require(found.all.last).perMeter
        #expect(abs(scale - 0.5) < 0.03, "\(scale)")
    }

    /// The tracker's unit shrinks along the way, but LiDAR notices, a bit later.
    @Test func evensOutAUnitThatChanges()
    {
        let speed: Float = 0.5
        let unit = { (t: Double) in Float(2 - t / 10) }
        var place: Float = 0
        let samples = (0..<300).map { k -> PoseSample in
            let t = Double(k) / 30
            if k > 0
            {
                place += speed / 30 * unit(t)
            }
            return PoseSample(
                time: t, turn: [0, 0, 0, 1], place: [place, 0, 0], distance: unit(t), support: 50, stretch: 0,
                perMeter: t < 1 ? 0 : unit(t - 1.5))
        }
        let even = PoseSample.even(samples)
        #expect(
            even.allSatisfy { $0.perMeter == 1 }
                && zip(even, samples).allSatisfy { abs($0.place.x - speed * Float($1.time)) < 0.15 && abs($0.distance - 1) < 0.15 },
            "\(even.last!)")
        let blind = samples.map {
            var s = $0
            s.perMeter = 0
            return s
        }
        #expect(PoseSample.even(blind) == blind)
    }

    /// Two phones see the same things, but count from places of their own. Most matches are wrong.
    @Test func linesUpTwoPhones() throws
    {
        var random = SeededRandom(state: 4)
        func any(_ size: Float) -> SIMD3<Float>
        {
            SIMD3(
                .random(in: -size...size, using: &random), .random(in: -size...size, using: &random),
                .random(in: -size...size, using: &random))
        }
        let truth = Similarity(scale: 1.05, rotation: simd_quatf(angle: 2.2, axis: [0, 0, 1]), translation: [1, -2, 0.4])
        let groups = (0..<12).map { _ in
            (0..<40).map { k -> (from: SIMD3<Float>, to: SIMD3<Float>) in
                let from = any(1.5)
                return (from, k < 14 ? truth.applied(to: from) + any(0.02) : any(2))
            }
        }
        let found = try #require(TakeAlignment.fit(groups))
        let place = found.move.similarity
        #expect(found.groups == 12 && abs(place.scale / truth.scale - 1) < 0.02)
        for _ in 0..<20
        {
            let p = any(1.5)
            #expect(simd_distance(place.applied(to: p), truth.applied(to: p)) < 0.03)
        }
        // Where nothing fits, too few agree.
        let wrong = TakeAlignment.fit((0..<12).map { _ in (0..<40).map { _ in (any(2), any(2)) } })
        #expect((wrong?.agree ?? 0) < 60 || (wrong?.groups ?? 0) < 3, "\(String(describing: wrong))")
        // There and back again
        let back = truth.inverse.after(truth)
        #expect(simd_distance(back.applied(to: [1, 2, 3]), [1, 2, 3]) < 1e-4)
    }

    @Test func putsWhatLidarSawInFrontOfTheCamera() throws
    {
        let camera = Camera(focal: [800, 800], center: [480, 640], width: 960, height: 1280)
        let near = 0.7 as Float
        // Too near on the left, 2 m away on the right
        let map = DepthPicture(time: .zero, width: 240, height: 320, meters: (0..<240 * 320).map { $0 % 240 < 120 ? near : 2 })
        let context = try #require(
            CGContext(
                data: nil, width: 24, height: 32, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        context.setFillColor(CGColor(srgbRed: 1, green: 0, blue: 0, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: 24, height: 16)) // The lower half, for y goes up here
        let points = PreviewScene.cloud(map, try #require(context.makeImage()), camera, perMeter: 3)
        #expect(!points.isEmpty && points.allSatisfy { abs($0.position.z - 6) < 1e-4 && $0.position.x > 0 })
        // A LiDAR that says less than 0.6 m sees what is near.
        #expect(nearestToTrust([Float](repeating: 0.7, count: 100)) > 0.7 && nearestToTrust([Float](repeating: 0.3, count: 100)) == 0)
        #expect(
            points.filter { $0.position.y > 0.2 }.allSatisfy { $0.color.x > 200 }
                && points.filter { $0.position.y < -0.2 }.allSatisfy { $0.color.x < 50 })
    }
}
