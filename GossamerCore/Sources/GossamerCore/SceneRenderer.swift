import Metal
import simd

/// Draws a scene's points and cameras, by themselves or over a splat.
public final class SceneRenderer
{
    private let device: MTLDevice, queue: MTLCommandQueue
    private let dots, lines: MTLRenderPipelineState, depth: MTLDepthStencilState
    private var scene = PreviewScene(shots: [], points: []), length: Float = 0
    private var points: MTLBuffer?, depthTexture: MTLTexture?

    public init(device: MTLDevice, pixelFormat: MTLPixelFormat = .bgra8Unorm) throws
    {
        guard let queue = device.makeCommandQueue(),
            let url = Bundle.module.url(forResource: "Scene", withExtension: "metal", subdirectory: "Shaders")
        else
        {
            throw GossamerError.gpu("can't draw cameras")
        }
        self.device = device
        self.queue = queue
        let library = try device.makeLibrary(source: String(contentsOf: url, encoding: .utf8), options: nil)
        func pipeline(_ vertex: String, _ fragment: String) throws -> MTLRenderPipelineState
        {
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = library.makeFunction(name: vertex)
            d.fragmentFunction = library.makeFunction(name: fragment)
            d.colorAttachments[0].pixelFormat = pixelFormat
            d.colorAttachments[0].isBlendingEnabled = true
            d.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
            d.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
            d.colorAttachments[0].sourceAlphaBlendFactor = .one
            d.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
            d.depthAttachmentPixelFormat = .depth32Float
            return try device.makeRenderPipelineState(descriptor: d)
        }
        dots = try pipeline("dotVertex", "dotFragment")
        lines = try pipeline("lineVertex", "lineFragment")
        let d = MTLDepthStencilDescriptor()
        d.depthCompareFunction = .greater
        d.isDepthWriteEnabled = true
        guard let state = device.makeDepthStencilState(descriptor: d) else
        {
            throw GossamerError.gpu("can't draw cameras")
        }
        depth = state
    }

    public func show(_ scene: PreviewScene)
    {
        self.scene = scene
        length = scene.markerLength
        let values = scene.points.map { Dot(position: SIMD4($0.position, 1), color: SIMD4(SIMD3<Float>($0.color) / 255, 1)) }
        points =
            values.isEmpty
            ? nil : device.makeBuffer(bytes: values, length: values.count * MemoryLayout<Dot>.stride, options: .storageModeShared)
    }

    /// `color` tells how to draw a photo's camera, nil to skip it. `overlay` keeps what the texture holds, and leaves out the points.
    public func draw(
        _ view: Camera, to texture: MTLTexture, overlay: Bool, scale: Float = 1, selected: Int? = nil, color: (Int) -> SIMD4<Float>?
    ) throws
    {
        guard let commands = queue.makeCommandBuffer(),
            let encoder = commands.makeRenderCommandEncoder(descriptor: renderPass(texture, overlay: overlay))
        else
        {
            throw GossamerError.gpu("can't draw cameras")
        }
        var uniforms = Uniforms(
            right: SIMD4(view.rotation.0, view.translation.x), down: SIMD4(view.rotation.1, view.translation.y),
            ahead: SIMD4(view.rotation.2, view.translation.z), focal: view.focal, center: view.center,
            size: SIMD2(Float(texture.width), Float(texture.height)), width: 1.5 * scale)
        if !overlay
        {
            drawPoints(encoder, uniforms)
        }
        // Always passes, never writes
        encoder.setDepthStencilState(device.makeDepthStencilState(descriptor: MTLDepthStencilDescriptor()))
        let cameraLines = { (shot: PreviewScene.Shot) in color(shot.photo).map { self.lines(shot, $0, eye: view.position) } ?? [] }
        drawLines(encoder, uniforms, scene.shots.filter { $0.photo != selected }.flatMap(cameraLines))
        uniforms.width = 3 * scale
        drawLines(encoder, uniforms, scene.shots.filter { $0.photo == selected }.flatMap(cameraLines))
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        if let error = commands.error
        {
            throw GossamerError.gpu("cameras: \(error.localizedDescription)")
        }
    }

    private func renderPass(_ texture: MTLTexture, overlay: Bool) -> MTLRenderPassDescriptor
    {
        if depthTexture?.width != texture.width || depthTexture?.height != texture.height
        {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .depth32Float, width: texture.width, height: texture.height, mipmapped: false)
            descriptor.usage = .renderTarget
            descriptor.storageMode = .private
            depthTexture = device.makeTexture(descriptor: descriptor)
        }
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = texture
        pass.colorAttachments[0].loadAction = overlay ? .load : .clear
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0.07, green: 0.07, blue: 0.075, alpha: 1)
        pass.depthAttachment.texture = depthTexture
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .dontCare
        pass.depthAttachment.clearDepth = 0
        return pass
    }

    private func drawPoints(_ encoder: MTLRenderCommandEncoder, _ uniforms: Uniforms)
    {
        guard let points else
        {
            return
        }
        var uniforms = uniforms
        encoder.setRenderPipelineState(dots)
        encoder.setDepthStencilState(depth)
        encoder.setVertexBuffer(points, offset: 0, index: 1)
        encoder.setVertexBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .point, vertexStart: 0, vertexCount: scene.points.count)
    }

    private func drawLines(_ encoder: MTLRenderCommandEncoder, _ uniforms: Uniforms, _ values: [Line])
    {
        guard !values.isEmpty,
            let buffer = device.makeBuffer(bytes: values, length: values.count * MemoryLayout<Line>.stride, options: .storageModeShared)
        else
        {
            return
        }
        var uniforms = uniforms
        encoder.setRenderPipelineState(lines)
        encoder.setVertexBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 0)
        encoder.setVertexBuffer(buffer, offset: 0, index: 1)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: values.count)
    }

    /// A pyramid that shows what the camera sees. Cameras right in front of the eye would only be in the way, and this may be looking
    /// through one.
    private func lines(_ shot: PreviewScene.Shot, _ color: SIMD4<Float>, eye: SIMD3<Float>) -> [Line]
    {
        let camera = shot.camera
        let apex = camera.position
        let visibility = min(max((simd_distance(apex, eye) / length - 1.5) / 3.5, 0), 1)
        guard visibility > 0 else
        {
            return []
        }
        var color = color
        color.w *= visibility
        let size = SIMD2(Float(camera.width), Float(camera.height))
        let corners = [SIMD2<Float>(0, 0), SIMD2(size.x, 0), size, SIMD2(0, size.y)].map { corner -> SIMD4<Float> in
            let ray = (corner - camera.center) / camera.focal * length
            return SIMD4(apex + camera.rotation.0 * ray.x + camera.rotation.1 * ray.y + camera.rotation.2 * length, 1)
        }
        return (0..<4).flatMap {
            [
                Line(from: SIMD4(apex, 1), to: corners[$0], color: color),
                Line(from: corners[$0], to: corners[($0 + 1) % 4], color: color)
            ]
        }
    }
}
