import CoreGraphics
import Metal
import simd

/// Upright sRGB pixels in GPU memory: 8-bit RGBA, row by row. Alpha is 0 where the photo shows nothing, as around the circle of a fisheye lens.
public struct PixelImage: @unchecked Sendable { // Never written after processing.
    let pixels: MTLBuffer
    public let width, height: Int

    /// A copy on the CPU.
    public var photo: Photo { Photo(width: width, height: height, rgba: pixels.array(of: UInt8.self, count: width * height * 4)) }
}

/// How a lens bends straight lines: a ray at distance r from the center lands at r (1 + k1 r² + k2 r⁴), in units of the
/// focal length (COLMAP's RADIAL model).
public struct Distortion: Sendable, Equatable {
    public var k1: Float = 0, k2: Float = 0
    public init(k1: Float = 0, k2: Float = 0) { (self.k1, self.k2) = (k1, k2) }

    func apply(_ ray: SIMD2<Float>) -> SIMD2<Float> {
        let r2 = simd_length_squared(ray)
        return ray * (1 + r2 * (k1 + r2 * k2))
    }

    /// The ray that lands at `bent`.
    func undo(_ bent: SIMD2<Float>) -> SIMD2<Float> {
        guard self != Distortion() else { return bent }
        let target = Double(simd_length(bent)), k1 = Double(k1), k2 = Double(k2)
        guard target > 0 else { return bent }
        var r = target
        for _ in 0..<20 {
            let r2 = r * r, slope = 1 + r2 * (3 * k1 + r2 * 5 * k2)
            guard slope > 0.1 else { r *= 0.9; continue } // Past the point where the model folds back
            let step = (r * (1 + r2 * (k1 + r2 * k2)) - target) / slope
            r -= step
            if abs(step) < 1e-9 { break }
        }
        return bent * Float(r / target)
    }

    /// The farthest a pixel of this camera moves.
    func largestShift(_ camera: Camera) -> Float {
        let corner = camera.center / camera.focal
        return [corner, SIMD2(corner.x, 0), SIMD2(0, corner.y), corner * 0.7].map { simd_length((apply($0) - $0) * camera.focal) }.max()!
    }

    /// The widest view of the same size without distortion that has no empty pixels.
    func corrected(_ camera: Camera) -> Camera {
        let size = SIMD2(Float(camera.width), Float(camera.height))
        func fits(_ zoom: Float) -> Bool {
            (0...32).allSatisfy { i in
                let t = Float(i) / 32
                return [SIMD2(t, 0), SIMD2(t, 1), SIMD2(0, t), SIMD2(1, t)].allSatisfy { edge in
                    let ray = (edge * size - camera.center) / (camera.focal * zoom), r2 = simd_length_squared(ray)
                    guard 1 + r2 * (3 * k1 + r2 * 5 * k2) > 0.1 else { return false }
                    let at = apply(ray) * camera.focal + camera.center
                    return at.x >= -0.01 && at.y >= -0.01 && at.x <= size.x + 0.01 && at.y <= size.y + 0.01
                }
            }
        }
        var (low, high) = (Float(0.5), Float(2)) // `high` always fits
        for _ in 0..<20 { let middle = (low + high) / 2; if fits(middle) { high = middle } else { low = middle } }
        var copy = camera
        copy.focal *= high
        return copy
    }
}

private struct ResampleUniforms {
    var column0, column1, offset: SIMD2<Float>
    var stored, output: SIMD2<UInt32>
    var cropOrigin, cropSize: SIMD2<Float>
    var focalOut = SIMD2<Float>(1, 1), centerOut = SIMD2<Float>.zero, focalIn = SIMD2<Float>(1, 1), centerIn = SIMD2<Float>.zero, distortion = SIMD2<Float>.zero
    var isBicubic: UInt32, correctsLens: UInt32 = 0, tableSize: UInt32 = 0, keepsMask: UInt32 = 0
    var side = matrix_identity_float3x3
    var circle = SIMD4<Float>.zero
    var rowLength: UInt32 = 0, isBlueFirst: UInt32 = 0 // A row is as long as `stored` if 0.
}

/// Everything that happens to a photo's pixels, in one pass on the GPU.
final class ImageProcessor {
    enum Filter { case triangle, bicubic }
    enum View {
        /// Part of the upright photo, in its pixels.
        case crop(origin: SIMD2<Float>, size: SIMD2<Float>)
        /// What `ideal` would have seen, from a photo that `camera` took through a lens with `distortion`. Both have the photo's upright size.
        case corrected(camera: Camera, distortion: Distortion, ideal: Camera)
        /// A side of a panorama or of a photo taken with the fisheye `lens`, or part of it, with these focal lengths and center in the output's pixels.
        case side(Panorama.Side, focal: SIMD2<Float>, center: SIMD2<Float>, lens: Fisheye? = nil)
    }

    let gpu: GPU
    private let resample, unroll, unbend, show: MTLComputePipelineState
    private var tables: [(space: CGColorSpace, table: MTLBuffer?)] = []

    init(gpu: GPU) throws {
        self.gpu = gpu
        resample = try gpu.pipeline("resample", in: "Photos")
        unroll = try gpu.pipeline("unroll", in: "Photos")
        unbend = try gpu.pipeline("unbend", in: "Photos")
        show = try gpu.pipeline("present", in: "Photos")
    }

    /// Resizes a view of each photo. All are encoded together.
    func process(_ photos: [(photo: DecodedPhoto, view: View, width: Int, height: Int)], filter: Filter = .bicubic) throws -> [PixelImage] {
        var results: [PixelImage] = []
        try gpu.run("photos") { commands in
            for (photo, view, width, height) in photos {
                let to = photo.orientation.toStored(width: Float(photo.width), height: Float(photo.height))
                var u = ResampleUniforms(column0: to.x, column1: to.y, offset: to.offset, stored: [UInt32(photo.width), UInt32(photo.height)],
                                         output: [UInt32(width), UInt32(height)], cropOrigin: .zero, cropSize: .one, isBicubic: filter == .bicubic ? 1 : 0)
                var kernel = resample
                switch view {
                case .crop(let origin, let size): (u.cropOrigin, u.cropSize) = (origin, size)
                case .corrected(let camera, let distortion, let ideal):
                    let out = ideal.resized(width: width, height: height)
                    (u.focalOut, u.centerOut, u.focalIn, u.centerIn) = (out.focal, out.center, camera.focal, camera.center)
                    (u.distortion, u.correctsLens) = ([distortion.k1, distortion.k2], 1)
                case .side(let side, let focal, let center, let lens):
                    (u.focalOut, u.centerOut, u.side, kernel) = (focal, center, side.turn.transpose, unroll)
                    if let lens {
                        (u.focalIn, u.centerIn, u.distortion, kernel) = (lens.focal, lens.center, [lens.distortion.k1, lens.distortion.k2], unbend)
                        (u.cropSize, u.circle) = ([Float(lens.width), Float(lens.height)], [lens.middle.x, lens.middle.y, min(lens.radius, 1e9), 0])
                    }
                }
                (u.rowLength, u.isBlueFirst) = (UInt32(photo.rowLength), photo.isBlueFirst ? 1 : 0)
                let colors = try photo.space.flatMap { try table(for: $0) }
                if colors != nil { u.tableSize = UInt32(ColorTable.size) }
                results.append(try encode(commands, &u, photo.pixels, colors, width, height, kernel))
            }
        }
        return results
    }

    /// Shrinks an image to 1/`scale`, like PyTorch's antialiased bilinear resize.
    func shrink(_ images: [PixelImage], by scale: Int) throws -> [PixelImage] {
        func size(_ n: Int) -> Int { max(1, Int((Double(n) / Double(scale)).rounded(.toNearestOrEven))) }
        var results: [PixelImage] = []
        try gpu.run("shrink photos") { commands in
            for image in images {
                let (w, h) = (size(image.width), size(image.height))
                var u = ResampleUniforms(column0: [1, 0], column1: [0, 1], offset: .zero, stored: [UInt32(image.width), UInt32(image.height)],
                                         output: [UInt32(w), UInt32(h)], cropOrigin: .zero, cropSize: [Float(image.width), Float(image.height)], isBicubic: 0, keepsMask: 1)
                results.append(try encode(commands, &u, image.pixels, nil, w, h))
            }
        }
        return results
    }

    func upload(_ photo: Photo) throws -> PixelImage {
        guard let buffer = gpu.device.makeBuffer(bytes: photo.rgba, length: photo.rgba.count, options: .storageModeShared) else {
            throw GossamerError.gpu("not enough memory for the photos")
        }
        return PixelImage(pixels: buffer, width: photo.width, height: photo.height)
    }

    /// Copies a rendered image of the texture's size.
    func present(_ image: MTLBuffer, to texture: MTLTexture, _ commands: MTLCommandBuffer) throws {
        try commands.compute { encoder in
            encoder.set(show, [0: image])
            encoder.setTexture(texture, index: 0)
            encoder.dispatchThreads(MTLSize(width: texture.width, height: texture.height, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
        }
    }

    private func encode(_ commands: MTLCommandBuffer, _ u: inout ResampleUniforms, _ source: MTLBuffer, _ table: MTLBuffer?, _ width: Int, _ height: Int, _ kernel: MTLComputePipelineState? = nil) throws -> PixelImage {
        guard let output = gpu.device.makeBuffer(length: width * height * 4, options: .storageModeShared) else {
            throw GossamerError.gpu("not enough memory for the photos")
        }
        try commands.compute { encoder in
            encoder.set(kernel ?? resample, [1: source, 2: output, 3: table ?? source])
            encoder.setBytes(&u, length: MemoryLayout<ResampleUniforms>.stride, index: 0)
            encoder.dispatchThreads(MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        }
        return PixelImage(pixels: output, width: width, height: height)
    }

    private func table(for space: CGColorSpace) throws -> MTLBuffer? {
        if let known = tables.first(where: { CFEqual($0.space, space) }) { return known.table }
        let table = try ColorTable.make(from: space).map { colors in
            guard let buffer = gpu.device.makeBuffer(bytes: colors, length: colors.count * 16, options: .storageModeShared) else { throw GossamerError.gpu("not enough memory") }
            return buffer
        }
        tables.append((space, table))
        return table
    }
}
