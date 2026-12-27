import Metal
import Foundation
import simd

/// One trainable Gaussian. The GPU reads and writes the same 14 tightly packed floats, in this order.
public struct Splat: Equatable, Sendable {
    public static let floatCount = 14

    init(floats f: [Float]) {
        self.init(position: [f[0], f[1], f[2]], logScale: [f[3], f[4], f[5]], rotation: [f[6], f[7], f[8], f[9]],
                  opacityLogit: f[10], dc: [f[11], f[12], f[13]])
    }

    public var position: SIMD3<Float>
    public var logScale: SIMD3<Float>
    /// Quaternion as w, x, y, z. Need not be normalized.
    public var rotation: SIMD4<Float>
    public var opacityLogit: Float
    /// Degree-0 spherical harmonic coefficients.
    public var dc: SIMD3<Float>

    public init(position: SIMD3<Float>, logScale: SIMD3<Float>, rotation: SIMD4<Float>,
                opacityLogit: Float, dc: SIMD3<Float>) {
        self.position = position
        self.logScale = logScale
        self.rotation = rotation
        self.opacityLogit = opacityLogit
        self.dc = dc
    }

    init(at p: UnsafePointer<Float>) {
        self.init(position: [p[0], p[1], p[2]], logScale: [p[3], p[4], p[5]], rotation: [p[6], p[7], p[8], p[9]],
                  opacityLogit: p[10], dc: [p[11], p[12], p[13]])
    }

    func write(to p: UnsafeMutablePointer<Float>) {
        for k in 0..<3 { (p[k], p[3 + k], p[11 + k]) = (position[k], logScale[k], dc[k]) }
        for k in 0..<4 { p[6 + k] = rotation[k] }
        p[10] = opacityLogit
    }

    /// Unit vectors of the splat's own axes, as columns.
    var axes: simd_float3x3 { simd_float3x3(simd_quatf(ix: rotation.y, iy: rotation.z, iz: rotation.w, r: rotation.x).normalized) }

    public var floats: [Float] {
        [position.x, position.y, position.z, logScale.x, logScale.y, logScale.z,
         rotation.x, rotation.y, rotation.z, rotation.w, opacityLogit, dc.x, dc.y, dc.z]
    }
}

/// How a splat moves and when it shows. The GPU reads and writes the same 5 tightly packed floats, in this order.
public struct Motion: Equatable, Sendable {
    public static let floatCount = 5
    /// Never moves or fades.
    public static let still = Motion(velocity: .zero, time: 0, logDuration: 100)

    /// World units per second.
    public var velocity: SIMD3<Float>
    /// Seconds into the clip at which the splat is at its position and shows most.
    public var time: Float
    /// Log of the standard deviation, in seconds, of the Gaussian by which it fades around `time`.
    public var logDuration: Float

    public init(velocity: SIMD3<Float>, time: Float, logDuration: Float) { (self.velocity, self.time, self.logDuration) = (velocity, time, logDuration) }
    init(at p: UnsafePointer<Float>) { self.init(velocity: [p[0], p[1], p[2]], time: p[3], logDuration: p[4]) }

    public var isStill: Bool { logDuration > 5 }
    var floats: [Float] { [velocity.x, velocity.y, velocity.z, time, logDuration] }
}

/// Every splat of a scene, in GPU buffers.
final class SplatModel {
    /// Degree 1 to 3 spherical harmonics: 15 coefficients of RGB.
    static let restCount = 45

    var geometry, rest, motion: MTLBuffer
    var count: Int

    init(device: MTLDevice, geometry: [Float], rest: [Float]?, motion: [Motion]? = nil) throws {
        count = geometry.count / Splat.floatCount
        precondition(motion == nil || motion!.count == count)
        precondition(rest == nil || rest!.count == count * Self.restCount)
        guard let g = device.makeBuffer(length: max(geometry.count * 4, 4), options: .storageModeShared),
              let m = device.makeBuffer(length: max(count * Motion.floatCount * 4, 4), options: .storageModeShared),
              let r = device.makeBuffer(length: max(count * Self.restCount * 4, 4), options: .storageModeShared)
        else { throw GossamerError.gpu("cannot allocate \(count) splats") }
        geometry.withUnsafeBytes { if $0.count > 0 { g.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) } }
        rest?.withUnsafeBytes { if $0.count > 0 { r.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) } }
        let floats = m.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<count { for (k, value) in (motion?[i] ?? .still).floats.enumerated() { floats[i * Motion.floatCount + k] = value } }
        (self.geometry, self.rest, self.motion) = (g, r, m)
    }

    var paths: [Motion] {
        let floats = motion.contents().assumingMemoryBound(to: Float.self)
        return (0..<count).map { Motion(at: floats + $0 * Motion.floatCount) }
    }
}

/// A pinhole camera, x right, y down, z forward (COLMAP). Pixel centers sit at +0.5.
public struct Camera: Sendable {
    /// Rows of the world-to-camera rotation.
    public var rotation: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>)
    public var translation: SIMD3<Float>
    public var focal: SIMD2<Float>
    public var center: SIMD2<Float>
    public var width: Int
    public var height: Int
    /// Seconds into the clip.
    public var time: Float = 0

    public init(rotation: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>) = ([1, 0, 0], [0, 1, 0], [0, 0, 1]),
                translation: SIMD3<Float> = .zero, focal: SIMD2<Float>, center: SIMD2<Float>,
                width: Int, height: Int) {
        self.rotation = rotation
        self.translation = translation
        self.focal = focal
        self.center = center
        self.width = width
        self.height = height
    }

    /// The same view at another image size.
    public func resized(width: Int, height: Int) -> Camera {
        let scale = SIMD2(Float(width) / Float(self.width), Float(height) / Float(self.height))
        var result = Camera(rotation: rotation, translation: translation, focal: focal * scale, center: center * scale, width: width, height: height)
        result.time = time
        return result
    }

    /// Where a point of the world appears in the image. Nil behind the camera.
    func project(_ p: SIMD3<Float>) -> SIMD2<Float>? {
        let q = SIMD3(simd_dot(rotation.0, p), simd_dot(rotation.1, p), simd_dot(rotation.2, p)) + translation
        return q.z > 1e-6 ? focal * SIMD2(q.x, q.y) / q.z + center : nil
    }

    /// Camera center in world space.
    public var position: SIMD3<Float> {
        -(rotation.0 * translation.x + rotation.1 * translation.y + rotation.2 * translation.z)
    }
}

public struct RenderSettings: Sendable {
    public var background: SIMD3<Float> = .zero
    /// Contributions below this alpha are dropped, which also bounds each splat's footprint.
    public var minAlpha: Float = 1 / 256
    /// A pixel stops blending once its transmittance reaches this.
    public var stopTransmittance: Float = 1 / 8192
    /// Scales the squared radius of the ellipse that decides which tiles a splat is drawn in. Below 1, faint rims are
    /// cut off at tile edges in exchange for speed. Render with the value used in training.
    public var coverage: Float = 1

    /// Tiles with more splats than this are worked on in parallel slices. Only affects speed.
    var sliceLength = 512
    /// Above 0, shows this divided by depth in red, instead of colors.
    var nearness: Float = 0

    public init() {}
}

public enum GossamerError: Error {
    case unsupportedDevice(String)
    case gpu(String)
    case scene(String)
    case model(String)
}

extension GossamerError: LocalizedError {
    public var errorDescription: String? {
        switch self {
        case .unsupportedDevice: "Gossamer needs a Mac with Apple silicon, or an iPhone 12 or newer."
        case .gpu(let reason) where reason.contains("memory"): "There is not enough memory. Try a smaller training size or fewer photos."
        case .gpu(let reason): "The graphics processor reported a problem: \(reason)"
        case .scene(let reason): reason.prefix(1).uppercased() + reason.dropFirst() + (reason.hasSuffix(".") ? "" : ".")
        case .model: "This copy of Gossamer is incomplete. Please install it again."
        }
    }
}
