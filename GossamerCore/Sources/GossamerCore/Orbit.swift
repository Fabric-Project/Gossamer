import simd

/// A viewpoint that turns around a target, for looking at a splat. Up is -y, as `Reconstruction` has it.
public struct Orbit: Sendable, Equatable, Codable
{
    public private(set) var target: SIMD3<Float>
    public private(set) var distance: Float
    /// In radians. Pitch is positive when looking up.
    public private(set) var yaw, pitch: Float
    /// Clockwise lean in radians. Only photos have one, and turning the view loses it.
    public private(set) var roll: Float = 0
    /// Focal length over image height, of an image of `shape`: width over height. All of that image is always in view.
    private var zoom, shape: Float

    /// Starts at one of the photos, turning around what the photos have in common.
    public init(_ found: Reconstruction)
    {
        let cameras = found.shots.map(\.camera)
        self.init(at: cameras[cameras.count / 2], among: cameras)
        roll = 0
        pitch = min(max(pitch, -Self.steepest), Self.steepest)
    }

    /// Sees what `camera` sees, and turns around what it has in common with `cameras`.
    public init(at camera: Camera, among cameras: [Camera])
    {
        let ahead = camera.rotation.2
        zoom = camera.focal.y / Float(camera.height)
        shape = Float(camera.width) / Float(camera.height)
        distance = max(simd_dot(Self.focus(cameras) - camera.position, ahead), 0.5)
        target = camera.position + ahead * distance
        yaw = atan2(ahead.x, ahead.z)
        pitch = min(max(asin(min(max(-ahead.y, -1), 1)), -1.5705), 1.5705)
        let a = axes
        roll = atan2(simd_dot(camera.rotation.0, a.down), simd_dot(camera.rotation.0, a.right))
    }

    /// All cameras from outside and above. Nil without cameras.
    public init?(over cameras: [Camera])
    {
        guard !cameras.isEmpty else
        {
            return nil
        }
        self.init(at: cameras[cameras.count / 2], among: cameras)
        let middle = cameras.map(\.position).reduce(target, +) / Float(cameras.count + 1)
        let reach = cameras.map { simd_distance($0.position, middle) }.sorted()[cameras.count * 9 / 10]
        target = middle
        roll = 0
        pitch = -0.55
        zoom = 1
        shape = 1.2
        distance = min(max(max(reach, simd_distance(middle, Self.focus(cameras))) * 2.4, 1), 200)
    }

    /// `places` from outside and a bit above. Most splats are on what was filmed from nearby, so only the nearest ones count.
    init(around places: [SIMD3<Float>])
    {
        func middle(_ values: [Float]) -> Float
        {
            values.isEmpty ? 0 : values.sorted()[values.count / 2]
        }
        let center = SIMD3(middle(places.map(\.x)), middle(places.map(\.y)), middle(places.map(\.z)))
        let reaches = places.map { simd_distance($0, center) }.sorted()
        let reach = reaches.isEmpty ? 1 : reaches[reaches.count * 3 / 10]
        target = center
        distance = min(max(reach * 1.5, 0.5), 200)
        yaw = 0
        pitch = -0.35
        zoom = 1
        shape = 1
    }

    /// The way from one viewpoint to another, `t` from 0 to 1.
    public static func between(_ a: Orbit, _ b: Orbit, _ t: Float) -> Orbit
    {
        if t >= 1
        {
            return b
        }
        func mix(_ x: Float, _ y: Float) -> Float
        {
            x + (y - x) * t
        }
        func turn(_ x: Float, _ y: Float) -> Float
        {
            x + remainder(y - x, 2 * .pi) * t
        }
        var o = a
        o.target = a.target + (b.target - a.target) * t
        o.distance = exp(mix(log(a.distance), log(b.distance)))
        o.yaw = turn(a.yaw, b.yaw)
        o.pitch = mix(a.pitch, b.pitch)
        o.roll = turn(a.roll, b.roll)
        o.zoom = mix(a.zoom, b.zoom)
        o.shape = mix(a.shape, b.shape)
        return o
    }

    private static let steepest: Float = 1.5

    /// The point closest to where all cameras look. Slightly drawn to 5 units ahead, which decides when they look in parallel.
    private static func focus(_ cameras: [Camera]) -> SIMD3<Float>
    {
        var m = simd_double3x3(0)
        var v = SIMD3<Double>.zero
        for c in cameras
        {
            let d = SIMD3<Double>(c.rotation.2)
            let p = SIMD3<Double>(c.position)
            let across = matrix_identity_double3x3 - simd_double3x3(columns: (d * d.x, d * d.y, d * d.z))
            m += across + 0.01 * matrix_identity_double3x3
            v += across * p + 0.01 * (p + 5 * d)
        }
        return SIMD3<Float>(m.inverse * v)
    }

    private var axes: (right: SIMD3<Float>, down: SIMD3<Float>, ahead: SIMD3<Float>)
    {
        let ahead = SIMD3(sin(yaw) * cos(pitch), -sin(pitch), cos(yaw) * cos(pitch))
        let right = simd_normalize(simd_cross([0, 1, 0], ahead))
        let down = simd_cross(ahead, right)
        return (right * cos(roll) + down * sin(roll), down * cos(roll) - right * sin(roll), ahead)
    }

    /// Drags the scene around, by a share of the view's height.
    public mutating func turn(by drag: SIMD2<Float>)
    {
        yaw += drag.x * .pi
        pitch = min(max(pitch - drag.y * .pi, -Self.steepest), Self.steepest)
        roll *= max(1 - 4 * simd_length(drag), 0)
    }

    /// Drags the scene sideways, by a share of the height of a view of `aspect`: width over height. The target follows the pointer.
    public mutating func pan(by drag: SIMD2<Float>, aspect: Float)
    {
        let a = axes
        target -= (a.right * drag.x + a.down * drag.y) * distance / (zoom * min(1, aspect / shape))
    }

    /// Moves closer for factors above 1.
    public mutating func approach(by factor: Float)
    {
        distance = min(max(distance / factor, 0.05), 200)
    }

    public func camera(width: Int, height: Int) -> Camera
    {
        let fitted = min(Float(height), Float(width) / shape)
        let a = axes
        let position = target - a.ahead * distance
        return Camera(
            rotation: (a.right, a.down, a.ahead),
            translation: -SIMD3(simd_dot(a.right, position), simd_dot(a.down, position), simd_dot(a.ahead, position)),
            focal: SIMD2(repeating: zoom * fitted), center: SIMD2(Float(width), Float(height)) / 2, width: width, height: height)
    }
}
