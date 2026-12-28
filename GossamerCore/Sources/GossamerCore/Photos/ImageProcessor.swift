import CoreGraphics
import Metal
import simd

/// Everything that happens to a photo's pixels, in one pass on the GPU.
final class ImageProcessor
{
    let gpu: GPU
    private let resample, unroll, unbend, show: MTLComputePipelineState
    private var tables: [(space: CGColorSpace, table: MTLBuffer?)] = []

    init(gpu: GPU) throws
    {
        self.gpu = gpu
        resample = try gpu.pipeline("resample", in: "Photos")
        unroll = try gpu.pipeline("unroll", in: "Photos")
        unbend = try gpu.pipeline("unbend", in: "Photos")
        show = try gpu.pipeline("present", in: "Photos")
    }

    /// Resizes a view of each photo. All are encoded together.
    func process(_ photos: [(photo: DecodedPhoto, view: View, width: Int, height: Int)], filter: Filter = .bicubic) throws -> [PixelImage]
    {
        var results: [PixelImage] = []
        try gpu.run("photos") { commands in
            for (photo, view, width, height) in photos
            {
                let to = photo.orientation.toStored(width: Float(photo.width), height: Float(photo.height))
                var u = ResampleUniforms(
                    column0: to.x, column1: to.y, offset: to.offset, stored: [UInt32(photo.width), UInt32(photo.height)],
                    output: [UInt32(width), UInt32(height)], cropOrigin: .zero, cropSize: .one, isBicubic: filter == .bicubic ? 1 : 0)
                var kernel = resample
                switch view
                {
                case .crop(let origin, let size):
                    u.cropOrigin = origin
                    u.cropSize = size
                case .corrected(let camera, let distortion, let ideal):
                    let out = ideal.resized(width: width, height: height)
                    u.focalOut = out.focal
                    u.centerOut = out.center
                    u.focalIn = camera.focal
                    u.centerIn = camera.center
                    u.distortion = [distortion.k1, distortion.k2]
                    u.correctsLens = 1
                case .side(let side, let focal, let center, let lens):
                    u.focalOut = focal
                    u.centerOut = center
                    u.side = side.turn.transpose
                    kernel = unroll
                    if let lens
                    {
                        u.focalIn = lens.focal
                        u.centerIn = lens.center
                        u.distortion = [lens.distortion.k1, lens.distortion.k2]
                        kernel = unbend
                        u.cropSize = [Float(lens.width), Float(lens.height)]
                        u.circle = [lens.middle.x, lens.middle.y, min(lens.radius, 1e9), 0]
                    }
                }
                u.rowLength = UInt32(photo.rowLength)
                u.isBlueFirst = photo.isBlueFirst ? 1 : 0
                let colors = try photo.space.flatMap { try table(for: $0) }
                if colors != nil
                {
                    u.tableSize = UInt32(ColorTable.size)
                }
                results.append(try encode(commands, &u, photo.pixels, colors, width, height, kernel))
            }
        }
        return results
    }

    /// Shrinks an image to 1/`scale`, like PyTorch's antialiased bilinear resize.
    func shrink(_ images: [PixelImage], by scale: Int) throws -> [PixelImage]
    {
        func size(_ n: Int) -> Int
        {
            max(1, Int((Double(n) / Double(scale)).rounded(.toNearestOrEven)))
        }
        var results: [PixelImage] = []
        try gpu.run("shrink photos") { commands in
            for image in images
            {
                let w = size(image.width)
                let h = size(image.height)
                var u = ResampleUniforms(
                    column0: [1, 0], column1: [0, 1], offset: .zero, stored: [UInt32(image.width), UInt32(image.height)],
                    output: [UInt32(w), UInt32(h)], cropOrigin: .zero, cropSize: [Float(image.width), Float(image.height)], isBicubic: 0,
                    keepsMask: 1)
                results.append(try encode(commands, &u, image.pixels, nil, w, h))
            }
        }
        return results
    }

    func upload(_ photo: Photo) throws -> PixelImage
    {
        guard let buffer = gpu.device.makeBuffer(bytes: photo.rgba, length: photo.rgba.count, options: .storageModeShared) else
        {
            throw GossamerError.gpu("not enough memory for the photos")
        }
        return PixelImage(pixels: buffer, width: photo.width, height: photo.height)
    }

    /// Copies a rendered image of the texture's size.
    func present(_ image: MTLBuffer, to texture: MTLTexture, _ commands: MTLCommandBuffer) throws
    {
        try commands.compute { encoder in
            encoder.set(show, [0: image])
            encoder.setTexture(texture, index: 0)
            encoder.dispatchThreads(
                MTLSize(width: texture.width, height: texture.height, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
        }
    }

    private func encode(
        _ commands: MTLCommandBuffer, _ u: inout ResampleUniforms, _ source: MTLBuffer, _ table: MTLBuffer?, _ width: Int, _ height: Int,
        _ kernel: MTLComputePipelineState? = nil
    ) throws -> PixelImage
    {
        guard let output = gpu.device.makeBuffer(length: width * height * 4, options: .storageModeShared) else
        {
            throw GossamerError.gpu("not enough memory for the photos")
        }
        try commands.compute { encoder in
            encoder.set(kernel ?? resample, [1: source, 2: output, 3: table ?? source])
            encoder.setBytes(&u, length: MemoryLayout<ResampleUniforms>.stride, index: 0)
            encoder.dispatchThreads(
                MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        }
        return PixelImage(pixels: output, width: width, height: height)
    }

    private func table(for space: CGColorSpace) throws -> MTLBuffer?
    {
        if let known = tables.first(where: { CFEqual($0.space, space) })
        {
            return known.table
        }
        let table = try ColorTable.make(from: space).map { colors in
            guard let buffer = gpu.device.makeBuffer(bytes: colors, length: colors.count * 16, options: .storageModeShared) else
            {
                throw GossamerError.gpu("not enough memory")
            }
            return buffer
        }
        tables.append((space, table))
        return table
    }
}
