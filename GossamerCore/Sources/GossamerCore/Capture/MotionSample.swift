import CoreMedia
import Foundation
import simd

/// How a phone moved, by its gyroscope and accelerometer. Axes are the phone's: x to the right, y up and z out of the screen.
public struct MotionSample: Sendable, Equatable
{
    /// Seconds into the movie
    public var time: Double
    /// In radians per second, without the sensor's drift
    public var turning: SIMD3<Float>
    /// In g, without gravity, and gravity itself
    public var acceleration, gravity: SIMD3<Float>
    /// Of the phone, as a quaternion x, y, z, w. It starts anywhere, but z is up.
    public var attitude: SIMD4<Float>

    public init(time: Double, turning: SIMD3<Float>, acceleration: SIMD3<Float>, gravity: SIMD3<Float>, attitude: SIMD4<Float>)
    {
        self.time = time
        self.turning = turning
        self.acceleration = acceleration
        self.gravity = gravity
        self.attitude = attitude
    }

    static let byteCount = 8 + 13 * 4

    /// Little-endian: the time as a double, then 13 floats
    public static func encode(_ samples: [MotionSample]) -> Data
    {
        var data = Data(capacity: samples.count * byteCount)
        func put<T: BitwiseCopyable>(_ value: T)
        {
            withUnsafeBytes(of: value) { data.append(contentsOf: $0) }
        }
        for s in samples
        {
            put(s.time)
            for v in [s.turning, s.acceleration, s.gravity]
            {
                for k in 0..<3
                {
                    put(v[k])
                }
            }
            for k in 0..<4
            {
                put(s.attitude[k])
            }
        }
        return data
    }

    public static func decode(_ data: Data) -> [MotionSample]
    {
        data.withUnsafeBytes { bytes in
            (0..<bytes.count / byteCount).map { i in
                let start = i * byteCount
                let f = (0..<13).map { bytes.loadUnaligned(fromByteOffset: start + 8 + $0 * 4, as: Float.self) }
                return MotionSample(
                    time: bytes.loadUnaligned(fromByteOffset: start, as: Double.self), turning: [f[0], f[1], f[2]],
                    acceleration: [f[3], f[4], f[5]], gravity: [f[6], f[7], f[8]], attitude: [f[9], f[10], f[11], f[12]])
            }
        }
    }
}
