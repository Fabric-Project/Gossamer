import CoreGraphics
import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct PanoramaTests
{
    /// A panorama whose colors tell the direction.
    private static func painted(width: Int) -> Photo
    {
        let height = width / 2
        return Photo(
            width: width, height: height,
            rgba: (0..<width * height).flatMap { i -> [UInt8] in
                let lon = ((Float(i % width) + 0.5) / Float(width) - 0.5) * 2 * .pi
                let lat = ((Float(i / width) + 0.5) / Float(height) - 0.5) * .pi
                let d = SIMD3(cos(lat) * sin(lon), sin(lat), cos(lat) * cos(lon)) * 100 + 128
                return [UInt8(d.x.rounded()), UInt8(d.y.rounded()), UInt8(d.z.rounded()), 255]
            })
    }

    @Test func sidesLookTheRightWay() throws
    {
        let processor = try ImageProcessor(gpu: GPU(device: MTLCreateSystemDefaultDevice()!))
        let whole = Self.painted(width: 512)
        let n = 64
        let decoded = DecodedPhoto(pixels: try processor.upload(whole).pixels, width: whole.width, height: whole.height)
        for side in Panorama.Side.allCases
        {
            #expect(abs(side.turn.determinant - 1) < 1e-6)
            let image = try processor.process([(decoded, .side(side, focal: SIMD2(repeating: 32), center: SIMD2(repeating: 32)), n, n)])[0]
                .photo.rgba
            var worst: Float = 0
            for y in 0..<n
            {
                for x in 0..<n
                {
                    let d = side.turn.transpose * simd_normalize(SIMD3((Float(x) + 0.5) / 32 - 1, (Float(y) + 0.5) / 32 - 1, 1)) * 100 + 128
                    let i = (y * n + x) * 4
                    worst = max(worst, simd_reduce_max(simd_abs(d - SIMD3(Float(image[i]), Float(image[i + 1]), Float(image[i + 2])))))
                }
            }
            #expect(worst < 3, "\(side): \(worst)")
        }
    }

    @Test func tellsPanoramasFromOtherPictures()
    {
        func image(_ photo: Photo) -> CGImage?
        {
            var bytes = photo.rgba
            return bytes.withUnsafeMutableBytes {
                CGContext(
                    data: $0.baseAddress, width: photo.width, height: photo.height, bitsPerComponent: 8, bytesPerRow: photo.width * 4,
                    space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)?.makeImage()
            }
        }
        let whole = Self.painted(width: 512)
        #expect(Panorama.isOne(width: 4000, height: 2000, small: image(whole)!))
        #expect(!Panorama.isOne(width: 4000, height: 2250, small: image(whole)!))
        let row = (0..<512).flatMap { x in [UInt8](repeating: UInt8(x / 2), count: 4) }
        let ramp = Photo(width: 512, height: 256, rgba: [[UInt8]](repeating: row, count: 256).flatMap { $0 }) // Its left and right edges differ
        #expect(!Panorama.isOne(width: 4000, height: 2000, small: image(ramp)!))
    }

    /// Eight panoramas of random points, whose cameras start slightly wrong. The sides must stay a cube.
    @Test func solvesTheSidesAsOne() throws
    {
        var random = SeededRandom(state: 5)
        func some(_ size: Float) -> SIMD3<Float>
        {
            size * SIMD3<Float>.random(in: -1...1, using: &random)
        }
        let points = (0..<600).map { _ in simd_normalize(some(1)) * Float.random(in: 4...12, using: &random) }
        let sides = Panorama.Side.allCases
        let count = 8
        func cameras(_ rig: Int, _ r: simd_float3x3, _ t: SIMD3<Float>) -> [Camera]
        {
            sides.map { side in
                let rows = (side.turn * r).transpose
                return Camera(
                    rotation: (rows[0], rows[1], rows[2]), translation: side.turn * t, focal: [400, 400], center: [400, 400], width: 800,
                    height: 800)
            }
        }
        let poses = (0..<count).map { _ in
            (simd_float3x3(simd_quatf(angle: .random(in: 0...3, using: &random), axis: simd_normalize(some(1)))), some(2))
        }
        let truth = poses.enumerated().flatMap { cameras($0.offset, $0.element.0, $0.element.1) }
        let tracks = points.map { p in
            Track(
                observations: truth.indices.compactMap { i in
                    guard let at = truth[i].project(p), at.x > 0, at.y > 0, at.x < 800, at.y < 800 else
                    {
                        return nil
                    }
                    return .init(photo: i, position: at)
                })
        }
        #expect(tracks.allSatisfy { $0.observations.count >= count }) // Every panorama sees every point
        let start = poses.enumerated().flatMap { k, pose in
            cameras(k, simd_float3x3(simd_quatf(angle: 0.03, axis: simd_normalize(some(1)))) * pose.0, pose.1 + some(0.1))
        }
        var solver = BundleAdjuster(
            cameras: start, shifts: true, isExact: [true], rigs: start.indices.map { $0 / 6 },
            turns: start.indices.map { sides[$0 % 6].turn },
            points: points.map { $0 + some(0.1) }, tracks: tracks)
        solver.solve(scale: 1)
        let found = solver.cameras
        let comparison = PoseComparison(estimated: found, reference: truth)
        #expect(comparison.rotationErrors.max()! < 0.01 && comparison.positionErrors.max()! < 0.001, "\(comparison)")
        for i in found.indices
        {
            #expect(simd_distance(found[i].position, found[i / 6 * 6].position) < 1e-4)
            #expect(found[i].focal == [400, 400] && found[i].center == [400, 400])
        }
    }
}
