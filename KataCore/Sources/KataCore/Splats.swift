import simd

/// One trainable Gaussian. The GPU reads and writes the same 14 tightly packed floats, in this order.
public struct Splat: Equatable, Sendable {
    public static let floatCount = 14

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

    public var floats: [Float] {
        [position.x, position.y, position.z, logScale.x, logScale.y, logScale.z,
         rotation.x, rotation.y, rotation.z, rotation.w, opacityLogit, dc.x, dc.y, dc.z]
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
}

public struct RenderSettings: Sendable {
    public var background: SIMD3<Float> = .zero
    /// Contributions below this alpha are dropped, which also bounds each splat's footprint.
    public var minAlpha: Float = 1 / 255
    /// A pixel stops blending once its transmittance reaches this.
    public var stopTransmittance: Float = 1 / 255

    public init() {}
}

/// How per-tile gradients are summed into per-splat gradients.
public enum Accumulation: String, CaseIterable, Sendable {
    /// Every (tile, splat) pair adds to the splat's record with float atomics.
    case atomic
    /// Every pair writes its own record. Records of one splat are contiguous, so one pass sums them.
    case records
}

public enum KataError: Error {
    case notImplemented
    case unsupportedDevice(String)
    case gpu(String)
}
