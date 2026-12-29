import simd

extension CameraPath
{
    struct Place: Sendable
    {
        /// Counted like `MovieSettings.start`
        var seconds: Double
        /// From the world to the camera, as `Camera` has it
        var turn: simd_quatf
        var position: SIMD3<Float>
        /// See `Reconstruction.Shot.gain`
        var gain = SIMD3<Float>.one
        /// How far the picture's middle moved on the sensor, as a share of the picture's width and height. Phones shift their lens or sensor against shaking.
        var shift = SIMD2<Float>.zero

        /// `usual` is the camera with the lens where it is on average.
        init(seconds: Double, camera: Camera, usual: Camera? = nil, gain: SIMD3<Float> = .one)
        {
            let size = SIMD2(Float(camera.width), Float(camera.height))
            self.init(
                seconds: seconds, turn: simd_quatf(simd_float3x3(rows: [camera.rotation.0, camera.rotation.1, camera.rotation.2])),
                position: camera.position, gain: gain,
                shift: usual.map { (camera.center - $0.center) / size } ?? .zero)
        }

        init(seconds: Double, turn: simd_quatf, position: SIMD3<Float>, gain: SIMD3<Float>, shift: SIMD2<Float>)
        {
            self.seconds = seconds
            self.turn = turn
            self.position = position
            self.gain = gain
            self.shift = shift
        }

        /// The place on a straight way to `next`, `share` of it from here
        func mixed(with next: Place, _ share: Float) -> Place
        {
            Place(
                seconds: seconds + (next.seconds - seconds) * Double(share), turn: simd_slerp(turn, next.turn, share),
                position: simd_mix(position, next.position, SIMD3(repeating: share)), gain: simd_mix(gain, next.gain, SIMD3(repeating: share)),
                shift: simd_mix(shift, next.shift, SIMD2(repeating: share)))
        }

        /// `camera` as it is from here
        func applied(to camera: Camera) -> Camera
        {
            let rows = simd_float3x3(turn).transpose
            var result = camera
            result.rotation = (rows[0], rows[1], rows[2])
            result.translation = -turn.act(position)
            result.center += shift * SIMD2(Float(camera.width), Float(camera.height))
            return result
        }
    }
}
