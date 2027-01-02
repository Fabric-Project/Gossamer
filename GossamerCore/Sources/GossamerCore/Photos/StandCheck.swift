import AVFoundation
import CoreGraphics
import Foundation

/// Tells from a movie's pictures whether its camera stood still: then most of what it shows stays in place, no matter who walks past.
enum StandCheck
{
    /// How many pictures are compared, and how large they are
    private static let count = 7, longestSide = 480
    /// Pixels: the side of a tile, and how far around one is looked for. Within `slack` it counts as in place, for stands shake a little.
    private static let side = 16, reach = 3, slack = 1
    /// Tiles with less contrast look the same everywhere. Brightness is from 0 to 255.
    private static let leastContrast: Float = 5
    private static let leastLikeness: Float = 0.8
    private static let fewestTiles = 20
    /// So many of the tiles have to stay in place in all but one of the pictures.
    /// Of 59 movies of phones, those in hands had 1% at most, and those on stands 35% or more.
    private static let leastShare: Float = 0.12

    struct Picture
    {
        let width, height: Int
        let values: [Float]
    }

    /// Nil if too little can be seen to tell
    static func stood(_ pictures: [Picture]) -> Bool?
    {
        let shares = shares(pictures).sorted()
        return shares.isEmpty ? nil : shares[min(1, shares.count - 1)] >= leastShare
    }

    /// For each picture but the middle one, the share of tiles that are where the middle one has them
    static func shares(_ pictures: [Picture]) -> [Float]
    {
        guard pictures.count > 1 else
        {
            return []
        }
        let middle = pictures[pictures.count / 2]
        let tiles = tiles(middle)
        guard tiles.count >= fewestTiles else
        {
            return []
        }
        return pictures.indices.filter { $0 != pictures.count / 2 }.map { k in
            Float(tiles.count { stays($0, middle, pictures[k]) }) / Float(tiles.count)
        }
    }

    static func pictures(_ movie: URL, track: CMPersistentTrackID?, length: Double) throws -> [Picture]
    {
        let times = (0..<count).map { CMTime(seconds: (Double($0) + 0.5) * length / Double(count), preferredTimescale: 600) }
        let tolerance = CMTime(seconds: length / Double(count) / 3, preferredTimescale: 600)
        return try Movie.frames(movie, track: track, times, longestSide: longestSide, tolerance: tolerance).compactMap(gray)
    }

    private static func gray(_ image: CGImage) -> Picture?
    {
        let (width, height) = (image.width, image.height)
        var bytes = [UInt8](repeating: 0, count: width * height)
        let isDrawn = bytes.withUnsafeMutableBytes { bytes in
            let context = CGContext(
                data: bytes.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width, space: CGColorSpaceCreateDeviceGray(),
                bitmapInfo: CGImageAlphaInfo.none.rawValue)
            context?.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return context != nil
        }
        return isDrawn ? Picture(width: width, height: height, values: bytes.map(Float.init)) : nil
    }

    private static func tiles(_ picture: Picture) -> [SIMD2<Int>]
    {
        let rows = stride(from: reach, to: picture.height - side - reach + 1, by: side)
        let columns = stride(from: reach, to: picture.width - side - reach + 1, by: side)
        return rows.flatMap { y in columns.map { SIMD2($0, y) } }.filter { spread(picture, $0).contrast >= leastContrast }
    }

    private static func spread(_ picture: Picture, _ at: SIMD2<Int>) -> (mean: Float, contrast: Float)
    {
        var (sum, squares) = (Float(0), Float(0))
        for y in at.y..<at.y + side
        {
            for x in at.x..<at.x + side
            {
                let value = picture.values[y * picture.width + x]
                sum += value
                squares += value * value
            }
        }
        let mean = sum / Float(side * side)
        return (mean, max(squares / Float(side * side) - mean * mean, 0).squareRoot())
    }

    private static func stays(_ tile: SIMD2<Int>, _ a: Picture, _ b: Picture) -> Bool
    {
        guard a.width == b.width, a.height == b.height else
        {
            return false
        }
        let shifts = (-reach...reach).flatMap { y in (-reach...reach).map { SIMD2($0, y) } }
        let tried = shifts.map { (shift: $0, likeness: likeness(a, tile, b, tile &+ $0)) }
        let best = tried.max { $0.likeness < $1.likeness }!
        return best.likeness >= leastLikeness && abs(best.shift.x) <= slack && abs(best.shift.y) <= slack
    }

    /// From -1 to 1, no matter how bright either is
    private static func likeness(_ a: Picture, _ tile: SIMD2<Int>, _ b: Picture, _ other: SIMD2<Int>) -> Float
    {
        let (own, theirs) = (spread(a, tile), spread(b, other))
        var sum: Float = 0
        for y in 0..<side
        {
            for x in 0..<side
            {
                sum += a.values[(tile.y + y) * a.width + tile.x + x] * b.values[(other.y + y) * b.width + other.x + x]
            }
        }
        return (sum / Float(side * side) - own.mean * theirs.mean) / max(own.contrast * theirs.contrast, 1e-3)
    }
}
