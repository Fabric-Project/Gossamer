import simd

/// Brightness between pixels, around a place
struct PatchSampler {
    private let pixels: UnsafeBufferPointer<UInt8>, width: Int, first: Int
    private let weights: SIMD4<Float>

    @inline(__always) init(_ pixels: UnsafeBufferPointer<UInt8>, _ width: Int, _ place: SIMD2<Float>) {
        self.pixels = pixels
        self.width = width
        first = Int(place.y) * width + Int(place.x)
        let a = place.x - Float(Int(place.x))
        let b = place.y - Float(Int(place.y))
        weights = SIMD4((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b)
    }

    @inline(__always) func value(_ x: Int, _ y: Int) -> Float {
        let k = first + y * width + x
        let upper = Float(pixels[k]) * weights.x + Float(pixels[k + 1]) * weights.y
        return upper + Float(pixels[k + width]) * weights.z + Float(pixels[k + width + 1]) * weights.w
    }
}
