import CoreMedia
import Foundation
import simd

/// Where the phone was while it filmed one frame, as far as it could tell by itself. See `PoseTracker`.
public struct PoseSample: Sendable, Equatable
{
    /// Seconds into the movie
    public var time: Double
    /// From the world, in which z is up, to the first camera (x to the right of the stored picture, y down, z forward), as a quaternion x, y, z, w
    public var turn: SIMD4<Float>
    /// Where the camera is, from where it was at the start. In the file, the unit is the take's own: most of what was seen first counts as 1.5 away.
    public var place: SIMD3<Float>
    /// How far away most of what it sees is, in the same unit
    public var distance: Float
    /// How many details agree. Few mean that the place is a guess.
    public var support: Int32
    /// Goes up when the phone lost its way. Places are only comparable where this is equal.
    public var stretch: Int32
    /// How many of its units make a meter, as LiDAR told in the last seconds, or 0.
    public var perMeter: Float

    public init(time: Double, turn: SIMD4<Float>, place: SIMD3<Float>, distance: Float, support: Int32, stretch: Int32, perMeter: Float = 0)
    {
        self.time = time
        self.turn = turn
        self.place = place
        self.distance = distance
        self.support = support
        self.stretch = stretch
        self.perMeter = perMeter
    }

    static let byteCount = 8 + 9 * 4 + 2 * 4

    /// Little-endian: the time as a double, then 9 floats and 2 whole numbers of 32 bits
    public static func encode(_ samples: [PoseSample]) -> Data
    {
        var data = Data(capacity: samples.count * byteCount)
        func put<T: BitwiseCopyable>(_ value: T)
        {
            withUnsafeBytes(of: value) { data.append(contentsOf: $0) }
        }
        for s in samples
        {
            put(s.time)
            for k in 0..<4
            {
                put(s.turn[k])
            }
            for k in 0..<3
            {
                put(s.place[k])
            }
            put(s.distance)
            put(s.perMeter)
            put(s.support)
            put(s.stretch)
        }
        return data
    }

    public static func decode(_ data: Data) -> [PoseSample]
    {
        data.withUnsafeBytes { bytes in
            (0..<bytes.count / byteCount).map { i in
                let start = i * byteCount
                let f = (0..<9).map { bytes.loadUnaligned(fromByteOffset: start + 8 + $0 * 4, as: Float.self) }
                func whole(_ k: Int) -> Int32
                {
                    bytes.loadUnaligned(fromByteOffset: start + 44 + k * 4, as: Int32.self)
                }
                return PoseSample(
                    time: bytes.loadUnaligned(fromByteOffset: start, as: Double.self), turn: [f[0], f[1], f[2], f[3]],
                    place: [f[4], f[5], f[6]], distance: f[7],
                    support: whole(0), stretch: whole(1), perMeter: f[8])
            }
        }
    }
}
