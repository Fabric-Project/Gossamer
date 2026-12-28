import CoreVideo
import GossamerTracking
import simd

/// What the tracker needs from a take
extension PoseTracker {
    /// Seconds from when a frame is said to begin to when its middle was read off the sensor
    private static let middle = 0.007

    /// How many pixels of a frame become one, across and down
    static func cell(_ width: Int) -> Int { max(width / 480, 1) }

    /// From directions in which z is up to those of the picture taken at `seconds`, as the phone's sensors tell. Nil if they don't.
    static func turn(_ motion: [MotionSample], at seconds: Double) -> simd_float3x3? {
        Sensed.attitude(motion, at: seconds + middle).map { Sensed.fromPhone(0) * simd_float3x3($0.inverse) }
    }

    /// The next frame of the wide camera, of which `picture` has the mean of every `cell` pixels square. `focal` and `center` are in the frame's own pixels.
    mutating func add(_ picture: GrayPicture, cell: Int, seconds: Double, focal: SIMD2<Float>, center: SIMD2<Float>, turn: simd_float3x3) -> PoseSample {
        let pose = add(Frame(seconds: seconds, picture: picture, focal: focal / Float(cell), center: center / Float(cell) - 0.5, turn: turn))
        return PoseSample(time: seconds, turn: simd_quatf(pose.turn).vector, place: pose.place, distance: pose.distance, support: Int32(pose.support), stretch: Int32(pose.stretch), perMeter: perMeter)
    }

    /// The same from the frame itself. Nil if it isn't known how the phone was turned.
    mutating func add(_ pixels: CVPixelBuffer, seconds: Double, focal: SIMD2<Float>, center: SIMD2<Float>, _ motion: [MotionSample]) -> PoseSample? {
        guard let turn = PoseTracker.turn(motion, at: seconds) else { return nil }
        CVPixelBufferLockBaseAddress(pixels, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixels, .readOnly) }
        guard let bytes = CVPixelBufferGetBaseAddressOfPlane(pixels, 0) else { return nil }
        let w = CVPixelBufferGetWidthOfPlane(pixels, 0), h = CVPixelBufferGetHeightOfPlane(pixels, 0), cell = Self.cell(w)
        return add(GrayPicture(bytes.assumingMemoryBound(to: UInt8.self), width: w, height: h, rowBytes: CVPixelBufferGetBytesPerRowOfPlane(pixels, 0), cell: cell),
                   cell: cell, seconds: seconds, focal: focal, center: center, turn: turn)
    }

    /// What LiDAR measured at `seconds`, as it is stored. False if that frame isn't known.
    @discardableResult mutating func compare(with depth: DepthPicture, at seconds: Double) -> Bool { compare(with: depth.meters, width: depth.width, height: depth.height, at: seconds) }
}

extension PoseSample {
    /// The same way in meters, where LiDAR tells how large a unit is. Along the way, the tracker's unit slowly changes, for it only knows it from the corners it
    /// follows, and those change. So each step gets the size that LiDAR saw at that time.
    public static func even(_ samples: [PoseSample]) -> [PoseSample] {
        var result = samples
        for (_, own) in Dictionary(grouping: samples.indices, by: { samples[$0].stretch }) where samples[own.last!].perMeter > 0 {
            let first = samples[own.first { samples[$0].perMeter > 0 }!].perMeter
            var ahead = own.startIndex, unit = first, place = SIMD3<Float>.zero
            for (k, i) in own.enumerated() {
                // LiDAR's word is about the last seconds, so the one from a bit later is the best.
                while ahead + 1 < own.count, samples[own[ahead]].time < samples[i].time + 1.5 { ahead += 1 }
                if samples[own[ahead]].perMeter > 0 { unit = samples[own[ahead]].perMeter }
                if k > 0 { place += (samples[i].place - samples[own[k - 1]].place) / unit }
                (result[i].place, result[i].distance, result[i].perMeter) = (place, samples[i].distance / unit, 1)
            }
        }
        return result
    }
}
