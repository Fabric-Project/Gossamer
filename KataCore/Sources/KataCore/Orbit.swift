import simd

/// A viewpoint that turns around a target, for looking at a splat. Up is -y, as `Reconstruction` has it.
public struct Orbit: Sendable, Equatable {
    public private(set) var target: SIMD3<Float>
    public private(set) var distance: Float
    /// In radians. Pitch is positive when looking up.
    public private(set) var yaw, pitch: Float
    /// Focal length over image height.
    private var zoom: Float

    /// Starts at one of the photos, turning around what the photos have in common.
    public init(_ found: Reconstruction) {
        let cameras = found.shots.map(\.camera), first = cameras[cameras.count / 2], ahead = first.rotation.2
        zoom = first.focal.y / Float(first.height)
        distance = max(simd_dot(Self.focus(cameras) - first.position, ahead), 0.5)
        target = first.position + ahead * distance
        yaw = atan2(ahead.x, ahead.z)
        pitch = min(max(asin(min(max(-ahead.y, -1), 1)), -Self.steepest), Self.steepest)
    }

    private static let steepest: Float = 1.5

    /// The point closest to where all cameras look. Slightly drawn to 5 units ahead, which decides when they look in parallel.
    private static func focus(_ cameras: [Camera]) -> SIMD3<Float> {
        var m = simd_double3x3(0), v = SIMD3<Double>.zero
        for c in cameras {
            let d = SIMD3<Double>(c.rotation.2), p = SIMD3<Double>(c.position), across = matrix_identity_double3x3 - simd_double3x3(columns: (d * d.x, d * d.y, d * d.z))
            m += across + 0.01 * matrix_identity_double3x3
            v += across * p + 0.01 * (p + 5 * d)
        }
        return SIMD3<Float>(m.inverse * v)
    }

    private var axes: (right: SIMD3<Float>, down: SIMD3<Float>, ahead: SIMD3<Float>) {
        let ahead = SIMD3(sin(yaw) * cos(pitch), -sin(pitch), cos(yaw) * cos(pitch)), right = simd_normalize(simd_cross([0, 1, 0], ahead))
        return (right, simd_cross(ahead, right), ahead)
    }

    /// Drags the scene around, by a share of the view's height.
    public mutating func turn(by drag: SIMD2<Float>) {
        yaw += drag.x * .pi
        pitch = min(max(pitch - drag.y * .pi, -Self.steepest), Self.steepest)
    }

    /// Drags the scene sideways, by a share of the view's height. The target follows the pointer.
    public mutating func pan(by drag: SIMD2<Float>) {
        let a = axes
        target -= (a.right * drag.x + a.down * drag.y) * distance / zoom
    }

    /// Moves closer for factors above 1.
    public mutating func approach(by factor: Float) { distance = min(max(distance / factor, 0.05), 200) }

    public func camera(width: Int, height: Int) -> Camera {
        let a = axes, position = target - a.ahead * distance
        return Camera(rotation: (a.right, a.down, a.ahead), translation: -SIMD3(simd_dot(a.right, position), simd_dot(a.down, position), simd_dot(a.ahead, position)),
                      focal: SIMD2(repeating: zoom * Float(height)), center: SIMD2(Float(width), Float(height)) / 2, width: width, height: height)
    }
}
