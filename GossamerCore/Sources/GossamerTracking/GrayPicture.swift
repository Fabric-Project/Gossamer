import Foundation
import simd

/// A small gray picture, and copies of half and a quarter of its size
public struct GrayPicture: Sendable
{
    static let levels = 3
    public let width, height: Int
    /// The largest first
    private(set) var pixels: [[UInt8]]

    /// `pixels` are rows without gaps.
    public init(width: Int, height: Int, pixels: [UInt8])
    {
        self.width = width
        self.height = height
        self.pixels = [pixels]
        for l in 1..<Self.levels
        {
            let w = width >> l
            let h = height >> l
            let from = width >> (l - 1)
            let larger = self.pixels[l - 1]
            self.pixels.append(
                [UInt8](unsafeUninitializedCapacity: w * h) { to, count in
                    larger.withUnsafeBufferPointer { p in
                        for y in 0..<h
                        {
                            for x in 0..<w
                            {
                                let k = 2 * (y * from + x)
                                let upper = Int(p[k]) + Int(p[k + 1])
                                let lower = Int(p[k + from]) + Int(p[k + from + 1])
                                to[y * w + x] = UInt8((upper + lower + 2) / 4)
                            }
                        }
                    }
                    count = w * h
                })
        }
    }

    /// The mean of every `cell` pixels square of a larger picture. A frame's brightness can stay where it is.
    public init(_ from: UnsafePointer<UInt8>, width: Int, height: Int, rowBytes: Int, cell: Int)
    {
        let w = width / cell
        let h = height / cell
        self.init(
            width: w, height: h,
            pixels: [UInt8](unsafeUninitializedCapacity: w * h) { to, count in
                var sums = [UInt32](repeating: 0, count: w)
                let share = UInt32(cell * cell)
                for y in 0..<h
                {
                    for x in 0..<w
                    {
                        sums[x] = 0
                    }
                    for v in 0..<cell
                    {
                        let row = from + (y * cell + v) * rowBytes
                        if cell == 4
                        {
                            for x in 0..<w
                            {
                                let p = row + x * 4
                                sums[x] &+= UInt32(p[0]) &+ UInt32(p[1]) &+ UInt32(p[2]) &+ UInt32(p[3])
                            }
                        }
                        else
                        {
                            for x in 0..<w
                            {
                                for u in 0..<cell
                                {
                                    sums[x] &+= UInt32(row[x * cell + u])
                                }
                            }
                        }
                    }
                    for x in 0..<w
                    {
                        to[y * w + x] = UInt8((sums[x] + share / 2) / share)
                    }
                }
                count = w * h
            })
    }

    /// Energy of the finest detail. Only comparable between pictures that show nearly the same.
    var sharpness: Float
    {
        pixels[0].withUnsafeBufferPointer { p in
            var sum = 0
            for y in stride(from: 1, to: height - 1, by: 2)
            {
                for x in 1..<width - 1
                {
                    let k = y * width + x
                    let d = 4 * Int(p[k]) - Int(p[k - 1]) - Int(p[k + 1]) - Int(p[k - width]) - Int(p[k + width])
                    sum += d * d
                }
            }
            return Float(sum) / Float(max(width * height / 2, 1))
        }
    }
}
