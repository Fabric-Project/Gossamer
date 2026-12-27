import CoreMedia
import Foundation
import simd

/// What a movie made by Gossamer Capture says about itself. See docs/CAPTURE.md for what else is in the file.
public struct CaptureInfo: Codable, Sendable, Equatable {
    public enum LensName: String, Codable, Sendable, CaseIterable { case wide, telephoto, ultraWide }

    /// One of the phone's cameras. They are in the order of the movie's video tracks.
    public struct Lens: Codable, Sendable, Equatable {
        public var name: LensName
        /// Size of the pictures as stored, which may be on their side
        public var width, height: Int
        /// In stored pixels, when recording began. Nil if the phone didn't tell.
        public var focal, center: SIMD2<Float>?
        /// Where the first camera's points are for this one: 3 rows of a 3 x 4 matrix, with the shift in millimeters. Nil if the phone didn't tell.
        public var fromFirst: [Float]?
        /// How the lens bends the picture, if the phone told: around where, in stored pixels, and by which share of their distance from there the video
        /// has things farther out than they'd be without that. Evenly spaced, from the middle to the farthest corner. LiDAR's depth is bent the same.
        public var bendCenter: SIMD2<Float>?, bend: [Float]?

        public init(name: LensName, width: Int, height: Int, focal: SIMD2<Float>? = nil, center: SIMD2<Float>? = nil, fromFirst: [Float]? = nil) {
            (self.name, self.width, self.height, self.focal, self.center, self.fromFirst) = (name, width, height, focal, center, fromFirst)
        }

        /// The focal length that would show as much on a full-frame camera, or 0
        var focal35: Double { focal.map { Double($0.x) / Double(simd_length(SIMD2(Float(width), Float(height)))) * 43.2666 } ?? 0 }
    }

    public var version = 1
    /// The same for all phones that recorded it together
    public var take: UUID
    public var phone: UUID
    public var phoneName, model: String
    public var isMain: Bool
    /// What the clock that all phones share said at second 0 of the movie, in nanoseconds, and by how much that may be wrong
    public var start, clockError: Int64
    /// The same moment by the main phone's calendar
    public var date: Date
    public var lenses: [Lens]
    /// Whether the phone called LiDAR's depth absolute, which means meters, and not relative. Nil if there is none, or it didn't tell.
    public var depthIsAbsolute: Bool?

    public init(take: UUID, phone: UUID, phoneName: String, model: String, isMain: Bool, start: Int64, clockError: Int64, date: Date, lenses: [Lens]) {
        (self.take, self.phone, self.phoneName, self.model, self.isMain) = (take, phone, phoneName, model, isMain)
        (self.start, self.clockError, self.date, self.lenses) = (start, clockError, date, lenses)
    }
}

/// How a phone moved, by its gyroscope and accelerometer. Axes are the phone's: x to the right, y up and z out of the screen.
public struct MotionSample: Sendable, Equatable {
    /// Seconds into the movie
    public var time: Double
    /// In radians per second, without the sensor's drift
    public var turning: SIMD3<Float>
    /// In g, without gravity, and gravity itself
    public var acceleration, gravity: SIMD3<Float>
    /// Of the phone, as a quaternion x, y, z, w. It starts anywhere, but z is up.
    public var attitude: SIMD4<Float>

    public init(time: Double, turning: SIMD3<Float>, acceleration: SIMD3<Float>, gravity: SIMD3<Float>, attitude: SIMD4<Float>) {
        (self.time, self.turning, self.acceleration, self.gravity, self.attitude) = (time, turning, acceleration, gravity, attitude)
    }

    static let byteCount = 8 + 13 * 4

    /// Little-endian: the time as a double, then 13 floats
    public static func encode(_ samples: [MotionSample]) -> Data {
        var data = Data(capacity: samples.count * byteCount)
        func put<T: BitwiseCopyable>(_ value: T) { withUnsafeBytes(of: value) { data.append(contentsOf: $0) } }
        for s in samples {
            put(s.time)
            for v in [s.turning, s.acceleration, s.gravity] { for k in 0..<3 { put(v[k]) } }
            for k in 0..<4 { put(s.attitude[k]) }
        }
        return data
    }

    public static func decode(_ data: Data) -> [MotionSample] {
        data.withUnsafeBytes { bytes in
            (0..<bytes.count / byteCount).map { i in
                let start = i * byteCount
                let f = (0..<13).map { bytes.loadUnaligned(fromByteOffset: start + 8 + $0 * 4, as: Float.self) }
                return MotionSample(time: bytes.loadUnaligned(fromByteOffset: start, as: Double.self), turning: [f[0], f[1], f[2]],
                                    acceleration: [f[3], f[4], f[5]], gravity: [f[6], f[7], f[8]], attitude: [f[9], f[10], f[11], f[12]])
            }
        }
    }
}

/// What one of the cameras was set to from some time on.
public struct LensSample: Codable, Sendable, Equatable {
    /// Seconds into the movie
    public var time: Double
    /// Number in `CaptureInfo.lenses`
    public var lens: Int
    /// In stored pixels
    public var focal, center: SIMD2<Float>?
    /// In seconds
    public var exposure: Double?
    public var iso: Double?

    public init(time: Double, lens: Int, focal: SIMD2<Float>? = nil, center: SIMD2<Float>? = nil, exposure: Double? = nil, iso: Double? = nil) {
        (self.time, self.lens, self.focal, self.center, self.exposure, self.iso) = (time, lens, focal, center, exposure, iso)
    }

    /// Whether it differs by enough to be worth writing down
    public func differs(from other: LensSample) -> Bool {
        func moved(_ a: SIMD2<Float>?, _ b: SIMD2<Float>?) -> Bool { a.map { a in b.map { simd_distance(a, $0) > 0.05 } ?? true } ?? false }
        return moved(focal, other.focal) || moved(center, other.center) || exposure != other.exposure || iso != other.iso
    }
}

/// What the clock that all phones share said at some time of a movie.
public struct ClockSample: Codable, Sendable, Equatable {
    /// Seconds into the movie
    public var time: Double
    /// In nanoseconds, and by how much that may be wrong
    public var shared, error: Int64

    public init(time: Double, shared: Int64, error: Int64) { (self.time, self.shared, self.error) = (time, shared, error) }
}

/// Names of what Gossamer Capture adds to its movies.
public enum CaptureKeys {
    public static let info = "mdta/graphics.fabric.gossamer.capture"
    public static let motion = "mdta/graphics.fabric.gossamer.motion"
    public static let lens = "mdta/graphics.fabric.gossamer.lens"
    public static let clock = "mdta/graphics.fabric.gossamer.clock"
    /// Timecode counts these per second: a multiple of all usual frame rates, and fine enough to line up movies.
    public static let timecodeRate: Int32 = 240
}
