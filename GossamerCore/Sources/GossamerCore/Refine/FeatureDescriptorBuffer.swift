import Foundation
import Metal

/// The descriptors of all photos in GPU memory: 128 16-bit floats per feature, of unit length. They hold the descriptors' bytes exactly.
///
/// Every 32 features are a tile, which holds their first 8 values, feature by feature, then their next 8, and so on. That is the order
/// in which Matching.metal reads them, as matrices of 8 x 8. Each photo's last tile is filled up with zeros.
struct FeatureDescriptorBuffer
{
    static let featuresPerTile = 32
    private static let valuesPerTile = featuresPerTile * Features.descriptorSize
    private static let valuesPerRow = 8

    /// Each byte divided by 512, as the bits of a 16-bit float. Swift has no `Float16` on Intel Macs, which Xcode compiles
    /// packages for as well when it builds for any Mac.
    static let halfFloatBits: [UInt16] = (0..<256).map(halfFloatBits(ofByte:))

    let buffer: MTLBuffer
    /// How many features each photo has
    let counts: [Int]
    /// Index of each photo's first tile among all
    private let firstTiles: [Int]

    init(_ features: [Features], device: MTLDevice) throws
    {
        counts = features.map(\.count)
        var totalCount = 0
        firstTiles = counts.map { count in
            defer { totalCount += Self.tileCount(count) }
            return totalCount
        }
        guard let buffer = device.makeBuffer(length: max(totalCount, 1) * Self.valuesPerTile * 2, options: .storageModeShared) else
        {
            throw GossamerError.gpu("not enough memory for the features")
        }
        self.buffer = buffer
        memset(buffer.contents(), 0, buffer.length)

        for photo in features.indices
        {
            write(features[photo].descriptors, ofPhoto: photo)
        }
    }

    static func tileCount(_ features: Int) -> Int
    {
        (features + featuresPerTile - 1) / featuresPerTile
    }

    func byteOffset(ofPhoto photo: Int) -> Int
    {
        firstTiles[photo] * Self.valuesPerTile * 2
    }

    private func write(_ descriptors: [UInt8], ofPhoto photo: Int)
    {
        let target = (buffer.contents() + byteOffset(ofPhoto: photo)).assumingMemoryBound(to: UInt16.self)
        for feature in 0..<counts[photo]
        {
            let (tile, row) = feature.quotientAndRemainder(dividingBy: Self.featuresPerTile)
            let start = tile * Self.valuesPerTile + row * Self.valuesPerRow
            for value in 0..<Features.descriptorSize
            {
                let (block, column) = value.quotientAndRemainder(dividingBy: Self.valuesPerRow)
                let place = start + block * Self.featuresPerTile * Self.valuesPerRow + column
                target[place] = Self.halfFloatBits[Int(descriptors[feature * Features.descriptorSize + value])]
            }
        }
    }

    private static func halfFloatBits(ofByte byte: Int) -> UInt16
    {
        guard byte > 0 else
        {
            return 0
        }
        let highestBit = byte.bitWidth - 1 - byte.leadingZeroBitCount
        let exponent = highestBit - 9 + 15
        let mantissa = (byte << (10 - highestBit)) & 0x3ff
        return UInt16(exponent << 10 | mantissa)
    }
}
