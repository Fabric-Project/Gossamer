import simd

/// Brightness between pixels and its slopes, around a place
struct SlopeSampler {
    private let pixels: UnsafeBufferPointer<UInt8>, width: Int, first: Int
    private let share: SIMD2<Float>

    @inline(__always) init(_ pixels: UnsafeBufferPointer<UInt8>, _ width: Int, _ place: SIMD2<Float>) {
        self.pixels = pixels
        self.width = width
        first = Int(place.y) * width + Int(place.x)
        share = SIMD2(place.x - Float(Int(place.x)), place.y - Float(Int(place.y)))
    }

    @inline(__always) private func value(_ x: Int, _ y: Int) -> Float {
        let k = first + y * width + x
        let upper = Float(pixels[k]) * (1 - share.x) + Float(pixels[k + 1]) * share.x
        let lower = Float(pixels[k + width]) * (1 - share.x) + Float(pixels[k + width + 1]) * share.x
        return upper * (1 - share.y) + lower * share.y
    }

    @inline(__always) func sample(_ x: Int, _ y: Int) -> SIMD3<Float> {
        [value(x, y), (value(x + 1, y) - value(x - 1, y)) / 2, (value(x, y + 1) - value(x, y - 1)) / 2]
    }
}
