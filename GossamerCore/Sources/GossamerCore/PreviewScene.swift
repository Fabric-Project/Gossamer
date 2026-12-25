import Metal
import simd

/// The cameras and points known so far, to look at while they are being worked out, and later along with the splat.
public struct PreviewScene: Sendable {
    public struct Shot: Sendable {
        /// Index of the photo.
        public var photo: Int
        public var camera: Camera
    }
    public var shots: [Shot]
    public var points: [ColmapScene.Point]

    public init(shots: [Shot], points: [ColmapScene.Point]) { (self.shots, self.points) = (shots, points) }

    /// With the cameras that training uses.
    public init(_ found: Reconstruction) {
        self.init(shots: found.shots.map { Shot(photo: $0.photo, camera: $0.distortion == Distortion() ? $0.camera : $0.distortion.corrected($0.camera)) }, points: found.points)
    }

    public func camera(of photo: Int) -> Camera? { shots.first { $0.photo == photo }?.camera }

    /// How long cameras are drawn: small enough that neighbors stay apart.
    var markerLength: Float {
        let places = shots.map(\.camera.position)
        guard places.count > 1 else { return 0.2 }
        let gaps = places.indices.map { i in places.indices.reduce(Float.infinity) { $1 == i ? $0 : min($0, simd_distance(places[i], places[$1])) } }
        return min(max(PoseComparison.median(gaps) * 0.8, 0.05), 0.4)
    }

    /// The photo whose camera is drawn at `position`, in pixels of `view`.
    public func photo(at position: SIMD2<Float>, in view: Camera, within radius: Float) -> Int? {
        let length = markerLength
        return shots.compactMap { shot -> (photo: Int, distance: Float)? in
            let middle = shot.camera.position + shot.camera.rotation.2 * length / 2
            let p = SIMD3(simd_dot(view.rotation.0, middle), simd_dot(view.rotation.1, middle), simd_dot(view.rotation.2, middle)) + view.translation
            guard p.z > 0.02, simd_distance(shot.camera.position, view.position) > length / 4 else { return nil }
            return (shot.photo, simd_distance(view.focal * SIMD2(p.x, p.y) / p.z + view.center, position))
        }.filter { $0.distance <= radius }.min { $0.distance < $1.distance }?.photo
    }
}

/// Draws a scene's points and cameras, by themselves or over a splat.
public final class SceneRenderer {
    private struct Uniforms { var right, down, ahead: SIMD4<Float>; var focal, center, size: SIMD2<Float>; var width: Float }
    private struct Line { var from, to, color: SIMD4<Float> }
    private struct Dot { var position, color: SIMD4<Float> }

    private let device: MTLDevice, queue: MTLCommandQueue
    private let dots, lines: MTLRenderPipelineState, depth: MTLDepthStencilState
    private var scene = PreviewScene(shots: [], points: []), length: Float = 0
    private var points: MTLBuffer?, depthTexture: MTLTexture?

    public init(device: MTLDevice, pixelFormat: MTLPixelFormat = .bgra8Unorm) throws {
        guard let queue = device.makeCommandQueue(), let url = Bundle.module.url(forResource: "Scene", withExtension: "metal", subdirectory: "Shaders") else { throw GossamerError.gpu("can't draw cameras") }
        (self.device, self.queue) = (device, queue)
        let library = try device.makeLibrary(source: String(contentsOf: url, encoding: .utf8), options: nil)
        func pipeline(_ vertex: String, _ fragment: String) throws -> MTLRenderPipelineState {
            let d = MTLRenderPipelineDescriptor()
            (d.vertexFunction, d.fragmentFunction) = (library.makeFunction(name: vertex), library.makeFunction(name: fragment))
            d.colorAttachments[0].pixelFormat = pixelFormat
            d.colorAttachments[0].isBlendingEnabled = true
            (d.colorAttachments[0].sourceRGBBlendFactor, d.colorAttachments[0].destinationRGBBlendFactor) = (.sourceAlpha, .oneMinusSourceAlpha)
            (d.colorAttachments[0].sourceAlphaBlendFactor, d.colorAttachments[0].destinationAlphaBlendFactor) = (.one, .oneMinusSourceAlpha)
            d.depthAttachmentPixelFormat = .depth32Float
            return try device.makeRenderPipelineState(descriptor: d)
        }
        (dots, lines) = (try pipeline("dotVertex", "dotFragment"), try pipeline("lineVertex", "lineFragment"))
        let d = MTLDepthStencilDescriptor()
        (d.depthCompareFunction, d.isDepthWriteEnabled) = (.greater, true)
        guard let state = device.makeDepthStencilState(descriptor: d) else { throw GossamerError.gpu("can't draw cameras") }
        depth = state
    }

    public func show(_ scene: PreviewScene) {
        (self.scene, length) = (scene, scene.markerLength)
        let values = scene.points.map { Dot(position: SIMD4($0.position, 1), color: SIMD4(SIMD3<Float>($0.color) / 255, 1)) }
        points = values.isEmpty ? nil : device.makeBuffer(bytes: values, length: values.count * MemoryLayout<Dot>.stride, options: .storageModeShared)
    }

    /// `color` tells how to draw a photo's camera, nil to skip it. `overlay` keeps what the texture holds, and leaves out the points.
    public func draw(_ view: Camera, to texture: MTLTexture, overlay: Bool, scale: Float = 1, selected: Int? = nil, color: (Int) -> SIMD4<Float>?) throws {
        if depthTexture?.width != texture.width || depthTexture?.height != texture.height {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: texture.width, height: texture.height, mipmapped: false)
            (d.usage, d.storageMode) = (.renderTarget, .private)
            depthTexture = device.makeTexture(descriptor: d)
        }
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = texture
        pass.colorAttachments[0].loadAction = overlay ? .load : .clear
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0.07, green: 0.07, blue: 0.075, alpha: 1)
        pass.depthAttachment.texture = depthTexture
        (pass.depthAttachment.loadAction, pass.depthAttachment.storeAction, pass.depthAttachment.clearDepth) = (.clear, .dontCare, 0)
        guard let commands = queue.makeCommandBuffer(), let encoder = commands.makeRenderCommandEncoder(descriptor: pass) else { throw GossamerError.gpu("can't draw cameras") }
        var u = Uniforms(right: SIMD4(view.rotation.0, view.translation.x), down: SIMD4(view.rotation.1, view.translation.y), ahead: SIMD4(view.rotation.2, view.translation.z),
                         focal: view.focal, center: view.center, size: SIMD2(Float(texture.width), Float(texture.height)), width: 1.5 * scale)
        if !overlay, let points {
            encoder.setRenderPipelineState(dots)
            encoder.setDepthStencilState(depth)
            encoder.setVertexBuffer(points, offset: 0, index: 1)
            encoder.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
            encoder.drawPrimitives(type: .point, vertexStart: 0, vertexCount: scene.points.count)
        }
        let eye = view.position
        func segments(_ shot: PreviewScene.Shot, _ color: SIMD4<Float>) -> [Line] {
            let c = shot.camera, apex = c.position
            // Cameras right in front of the eye would only be in the way, and this may be looking through one.
            let t = min(max((simd_distance(apex, eye) / length - 1.5) / 3.5, 0), 1)
            guard t > 0 else { return [] }
            var color = color
            color.w *= t
            let corners = [SIMD2<Float>(0, 0), SIMD2(Float(c.width), 0), SIMD2(Float(c.width), Float(c.height)), SIMD2(0, Float(c.height))].map { corner -> SIMD4<Float> in
                let ray = (corner - c.center) / c.focal * length
                return SIMD4(apex + c.rotation.0 * ray.x + c.rotation.1 * ray.y + c.rotation.2 * length, 1)
            }
            return (0..<4).flatMap { [Line(from: SIMD4(apex, 1), to: corners[$0], color: color), Line(from: corners[$0], to: corners[($0 + 1) % 4], color: color)] }
        }
        func drawLines(_ values: [Line]) {
            guard !values.isEmpty, let buffer = device.makeBuffer(bytes: values, length: values.count * MemoryLayout<Line>.stride, options: .storageModeShared) else { return }
            encoder.setRenderPipelineState(lines)
            encoder.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
            encoder.setVertexBuffer(buffer, offset: 0, index: 1)
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: values.count)
        }
        let off = MTLDepthStencilDescriptor() // Always passes, never writes
        encoder.setDepthStencilState(device.makeDepthStencilState(descriptor: off))
        drawLines(scene.shots.filter { $0.photo != selected }.flatMap { shot in color(shot.photo).map { segments(shot, $0) } ?? [] })
        u.width = 3 * scale
        drawLines(scene.shots.filter { $0.photo == selected }.flatMap { shot in color(shot.photo).map { segments(shot, $0) } ?? [] })
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        if let error = commands.error { throw GossamerError.gpu("cameras: \(error.localizedDescription)") }
    }
}
