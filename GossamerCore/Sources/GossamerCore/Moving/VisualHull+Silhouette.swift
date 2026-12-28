import simd

extension VisualHull
{
    /// Who moves in one picture, and the picture itself. `MovingGPU` makes them.
    struct Silhouette: Sendable
    {
        var width, height: Int
        /// 1 for whoever moves, slightly grown
        var mask: Shared<UInt8>
        /// 1 only well within them, where the picture surely shows them and nothing behind
        var core: Shared<UInt8>
        var colors: Shared<SIMD4<UInt8>>

        /// The mask's value at a place from 0 to 1 across and down
        subscript(at: SIMD2<Float>) -> UInt8 { mask[index(at)] }
        subscript(core at: SIMD2<Float>) -> UInt8 { core[index(at)] }
        private func index(_ at: SIMD2<Float>) -> Int
        {
            min(max(Int(at.y * Float(height)), 0), height - 1) * width + min(max(Int(at.x * Float(width)), 0), width - 1)
        }
    }
}
