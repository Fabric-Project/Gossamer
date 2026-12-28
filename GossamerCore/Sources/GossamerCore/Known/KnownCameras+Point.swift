import simd

extension KnownCameras
{
    /// Double precision, for maps may put a scene millions of meters from their middle.
    struct Point: Sendable
    {
        var position: SIMD3<Double>
        var color: SIMD3<UInt8>
    }
}
