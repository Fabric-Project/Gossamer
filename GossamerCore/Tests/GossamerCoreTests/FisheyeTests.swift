import CoreGraphics
import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct FisheyeTests
{
    private static func lens(_ size: Int = 1000) -> Fisheye
    {
        var lens = Fisheye(
            width: size, height: size, circle: .init(middle: SIMD2(repeating: Float(size) / 2 + 4), radius: Float(size) * 0.45))
        lens.distortion = Distortion(k1: -0.04, k2: 0.002)
        return lens
    }

    /// A photo whose colors tell the direction, black outside the circle.
    private static func painted(_ lens: Fisheye) -> Photo
    {
        Photo(
            width: lens.width, height: lens.height,
            rgba: (0..<lens.width * lens.height).flatMap { i -> [UInt8] in
                let p = SIMD2(Float(i % lens.width) + 0.5, Float(i / lens.width) + 0.5)
                guard simd_distance(p, lens.middle) <= lens.radius else
                {
                    return [0, 0, 0, 255]
                }
                let d = lens.ray(p) * 100 + 128
                return [UInt8(d.x.rounded()), UInt8(d.y.rounded()), UInt8(d.z.rounded()), 255]
            })
    }

    private static func image(_ photo: Photo) -> CGImage
    {
        var bytes = photo.rgba
        return bytes.withUnsafeMutableBytes {
            CGContext(
                data: $0.baseAddress, width: photo.width, height: photo.height, bitsPerComponent: 8, bytesPerRow: photo.width * 4,
                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!.makeImage()!
        }
    }

    @Test func raysLandWhereTheyCameFrom()
    {
        let lens = Self.lens()
        for at in [SIMD2<Float>(504, 504), [600, 420], [120, 500], [700, 850]]
        {
            #expect(simd_distance(lens.project(lens.ray(at)), at) < 0.01)
        }
        #expect(simd_distance(lens.scaled(0.5).project(lens.ray([600, 420])), [300, 210]) < 0.01)
    }

    @Test func findsTheCircle() throws
    {
        let lens = Self.lens()
        let found = try #require(Fisheye.Circle(in: Self.image(Self.painted(lens))))
        #expect(simd_distance(found.middle * 1000, lens.middle) < 4 && abs(found.radius * 1000 - lens.radius) < 5)
        let plain = Photo(width: 300, height: 200, rgba: [UInt8](repeating: 90, count: 300 * 200 * 4))
        let dark = Photo(width: 300, height: 200, rgba: [UInt8](repeating: 3, count: 300 * 200 * 4))
        #expect(Fisheye.Circle(in: Self.image(plain)) == nil && Fisheye.Circle(in: Self.image(dark)) == nil)
    }

    /// Together, the flat pictures show all that the photo does, each in the right direction, and nothing where it shows nothing.
    @Test func cutsShowEverything() throws
    {
        let lens = Self.lens(600)
        let whole = Self.painted(lens)
        let processor = try ImageProcessor(gpu: GPU(device: MTLCreateSystemDefaultDevice()!))
        let cuts = lens.cuts()
        #expect(cuts.count == 5)
        let decoded = DecodedPhoto(pixels: try processor.upload(whole).pixels, width: whole.width, height: whole.height)
        for cut in cuts
        {
            let image = try processor.process([
                (decoded, .side(cut.side, focal: SIMD2(repeating: cut.focal), center: cut.center, lens: lens), cut.width, cut.height)
            ])[0]
            let rgba = image.photo.rgba
            let half = try processor.shrink([image], by: 2)[0]
            var worst: Float = 0
            var wrong = 0
            var hidden = 0
            for y in 0..<cut.height
            {
                for x in 0..<cut.width
                {
                    let d = simd_normalize(
                        cut.side.turn.transpose * SIMD3((SIMD2(Float(x) + 0.5, Float(y) + 0.5) - cut.center) / cut.focal, 1))
                    let i = (y * cut.width + x) * 4
                    if (rgba[i + 3] != 0) != lens.sees(d)
                    {
                        wrong += 1
                    }
                    if rgba[i + 3] == 0
                    {
                        hidden += 1
                    }
                    guard lens.sees(d, margin: 4) else
                    {
                        continue
                    }
                    worst = max(
                        worst, simd_reduce_max(simd_abs(d * 100 + 128 - SIMD3(Float(rgba[i]), Float(rgba[i + 1]), Float(rgba[i + 2])))))
                }
            }
            #expect(worst < 4 && wrong * 200 < cut.width * cut.height, "\(cut.side): \(worst), \(wrong)")
            let masked = stride(from: 3, to: half.width * half.height * 4, by: 4).count { half.photo.rgba[$0] == 0 }
            #expect(masked * 4 >= hidden - 4 * (cut.width + cut.height) && (cut.side == .front || masked > 0))
        }
        for y in stride(from: 5, to: 600, by: 10)
        {
            for x in stride(from: 5, to: 600, by: 10)
            {
                let d = lens.ray([Float(x), Float(y)])
                guard lens.sees(d) else
                {
                    continue
                }
                #expect(
                    cuts.contains { cut in
                        let q = cut.side.turn * d
                        let at = SIMD2(q.x, q.y) / q.z * cut.focal + cut.center
                        return q.z > 0 && at.x >= -1 && at.y >= -1 && at.x <= Float(cut.width) + 1 && at.y <= Float(cut.height) + 1
                    })
            }
        }
    }

    /// Random points through a lens that is guessed wrong, by cameras that start slightly wrong.
    @Test func solvesTheLens()
    {
        var random = SeededRandom(state: 7)
        var truth = Self.lens()
        truth.center = [508, 495]
        func some(_ size: Float) -> SIMD3<Float>
        {
            size * SIMD3<Float>.random(in: -1...1, using: &random)
        }
        let points = (0..<800).map { _ in simd_normalize(some(1)) * Float.random(in: 4...12, using: &random) }
        func camera(_ r: simd_float3x3, _ t: SIMD3<Float>, _ lens: Fisheye) -> Camera
        {
            let rows = r.transpose
            return Camera(
                rotation: (rows[0], rows[1], rows[2]), translation: t, focal: lens.focal, center: lens.center, width: lens.width,
                height: lens.height)
        }
        let poses = (0..<12).map { _ in
            (simd_float3x3(simd_quatf(angle: .random(in: 0...3, using: &random), axis: simd_normalize(some(1)))), some(2))
        }
        var kept: [SIMD3<Float>] = []
        var tracks: [Track] = []
        for p in points
        {
            let seen = poses.enumerated().compactMap { k, pose -> Track.Observation? in
                let d = pose.0 * p + pose.1
                return truth.sees(d) ? .init(photo: k, position: truth.project(d)) : nil
            }
            if seen.count >= 3
            {
                kept.append(p)
                tracks.append(Track(observations: seen))
            }
        }
        var guess = truth
        guess.focal = truth.focal * 1.08
        guess.center = [500, 500]
        guess.distortion = Distortion()
        let start = poses.map {
            camera(simd_float3x3(simd_quatf(angle: 0.02, axis: simd_normalize(some(1)))) * $0.0, $0.1 + some(0.05), guess)
        }
        var solver = BundleAdjuster(
            cameras: start, bends: [true], shifts: true, isFisheye: [true], points: kept.map { $0 + some(0.05) }, tracks: tracks)
        solver.solve(scale: 20, iterations: 60)
        solver.solve(scale: 1, iterations: 60, until: 1e-9)
        let found = solver.cameras
        let bend = solver.distortions[0]
        let comparison = PoseComparison(estimated: found, reference: poses.map { camera($0.0, $0.1, truth) })
        #expect(
            simd_reduce_max(simd_abs(found[0].focal / truth.focal - 1)) < 0.002 && abs(bend.k1 + 0.04) < 0.002
                && abs(bend.k2 - 0.002) < 0.001, "\(found[0].focal) \(bend)")
        #expect(comparison.positionErrors.max()! < 0.01, "\(comparison)")
    }

    @Test func readsWhatMoviesSay()
    {
        func box(_ name: String, _ inside: [UInt8]) -> [UInt8]
        {
            let n = UInt32(inside.count + 8)
            return [24, 16, 8, 0].map { UInt8(n >> $0 & 255) } + Array(name.utf8) + inside
        }
        func zeros(_ n: Int) -> [UInt8]
        {
            [UInt8](repeating: 0, count: n)
        }
        func movie(_ tags: [UInt8], _ more: [UInt8] = []) -> [UInt8]
        {
            box(
                "moov",
                box("mvhd", zeros(100))
                    + box(
                        "trak",
                        box("mdia", box("minf", box("stbl", box("stsd", zeros(8) + box("hvc1", zeros(78) + box("hvcC", zeros(9)) + tags)))))
                            + more))
        }
        func sphere(_ kind: [UInt8]) -> [UInt8]
        {
            box("sv3d", box("svhd", zeros(5)) + box("proj", box("prhd", zeros(16)) + kind))
        }
        #expect(Projection.parse(movie([])) == nil)
        #expect(Projection.parse(movie(sphere(box("equi", zeros(20))))) == .panorama)
        #expect(Projection.parse(movie(box("st3d", zeros(4) + [1]) + sphere(box("equi", zeros(20))))) == .unknown) // Two eyes
        #expect(Projection.parse(movie(sphere(box("cbmp", zeros(12))))) == .unknown)
        let id: [UInt8] = [0xff, 0xcc, 0x82, 0x63, 0xf8, 0x55, 0x4a, 0x93, 0x88, 0x14, 0x58, 0x7a, 0x02, 0x52, 0x1f, 0xdd]
        let text =
            "<rdf:SphericalVideo><GSpherical:Spherical>true</GSpherical:Spherical><GSpherical:ProjectionType>equirectangular</GSpherical:ProjectionType></rdf:SphericalVideo>"
        #expect(Projection.parse(movie([], box("uuid", id + Array(text.utf8)))) == .panorama)
        #expect(Projection.parse(Array(movie(sphere(box("equi", zeros(20)))).dropLast(30))) == nil) // Cut off
    }
}
