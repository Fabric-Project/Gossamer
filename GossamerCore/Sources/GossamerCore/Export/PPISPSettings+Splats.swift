import simd

extension PPISP.Settings
{
    /// Turns the first harmonic's factor into a color.
    private static let meanColorScale: Float = 0.28209479
    private static let slopeStep: Float = 0.01

    /// Changes a splat's mean color as `develop` does, and how it varies with the direction by as much as `develop` does around there.
    /// `harmonics` holds `count` values per channel.
    func apply(to mean: UnsafeMutablePointer<Float>, harmonics: UnsafeMutablePointer<Float>, count: Int = 15)
    {
        let color = 0.5 + Self.meanColorScale * SIMD3(mean[0], mean[1], mean[2])
        let clampedColor = simd_clamp(color, SIMD3(repeating: Self.slopeStep), SIMD3(repeating: 1 - Self.slopeStep))
        let slopes = developSlopes(around: clampedColor)
        let developedColor = develop(clampedColor) + slopes * (color - clampedColor)

        for channel in 0..<3
        {
            mean[channel] = (developedColor[channel] - 0.5) / Self.meanColorScale
        }
        for index in 0..<count
        {
            turnHarmonic(harmonics + index, by: slopes, channelStride: count)
        }
    }

    private func developSlopes(around color: SIMD3<Float>) -> simd_float3x3
    {
        var slopes = simd_float3x3()
        for channel in 0..<3
        {
            var change = SIMD3<Float>.zero
            change[channel] = Self.slopeStep
            slopes[channel] = (develop(color + change) - develop(color - change)) / (2 * Self.slopeStep)
        }
        return slopes
    }

    private func turnHarmonic(_ harmonic: UnsafeMutablePointer<Float>, by slopes: simd_float3x3, channelStride: Int)
    {
        let turned = slopes * SIMD3(harmonic[0], harmonic[channelStride], harmonic[2 * channelStride])
        for channel in 0..<3
        {
            harmonic[channel * channelStride] = turned[channel]
        }
    }
}
