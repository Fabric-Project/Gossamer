import Foundation
import Metal

/// The descriptors of all photos in GPU memory, twice: as they are, and shortened to what tells most, which is faster to compare.
///
/// Every 32 features are a tile, which holds their first 8 shortened values, feature by feature, then their next 8, and so on. That is the
/// order in which Matching.metal reads them, as matrices of 8 x 8. Each photo's last tile is filled up with zeros.
struct FeatureDescriptorBuffer
{
    static let featuresPerTile = 32

    /// 128 bytes per feature
    let exact: MTLBuffer
    /// `shortLength` 16-bit floats per feature
    let short: MTLBuffer
    let shortLength: Int
    /// How many features each photo has
    let counts: [Int]
    /// Index of each photo's first tile among all
    private let firstTiles: [Int]
    /// Index of each photo's first feature among all
    private let firstFeatures: [Int]

    private var bytesPerTile: Int { Self.featuresPerTile * shortLength * 2 }

    init(_ features: [Features], gpu: GPU) throws
    {
        let basis = DescriptorBasis(features)
        shortLength = basis.count
        counts = features.map(\.count)
        let tileCounts = counts.map(Self.tileCount)
        firstTiles = Self.starts(tileCounts)
        firstFeatures = Self.starts(counts)
        exact = try Self.buffer(counts.reduce(0, +) * Features.descriptorSize, gpu)
        short = try Self.buffer(tileCounts.reduce(0, +) * Self.featuresPerTile * basis.count * 2, gpu)

        for photo in features.indices
        {
            let target = UnsafeMutableRawBufferPointer(
                start: exact.contents() + exactOffset(ofPhoto: photo), count: features[photo].descriptors.count)
            _ = features[photo].descriptors.withUnsafeBytes { $0.copyBytes(to: target) }
        }
        try shorten(basis, gpu)
    }

    static func tileCount(_ features: Int) -> Int
    {
        (features + featuresPerTile - 1) / featuresPerTile
    }

    func shortOffset(ofPhoto photo: Int) -> Int
    {
        firstTiles[photo] * bytesPerTile
    }

    func exactOffset(ofPhoto photo: Int) -> Int
    {
        firstFeatures[photo] * Features.descriptorSize
    }

    private static func starts(_ counts: [Int]) -> [Int]
    {
        var sum = 0
        return counts.map { count in
            defer { sum += count }
            return sum
        }
    }

    private static func buffer(_ length: Int, _ gpu: GPU) throws -> MTLBuffer
    {
        // Metal fills new buffers with zeros.
        guard let buffer = gpu.device.makeBuffer(length: max(length, 16), options: .storageModeShared) else
        {
            throw GossamerError.gpu("not enough memory for the features")
        }
        return buffer
    }

    private func shorten(_ basis: DescriptorBasis, _ gpu: GPU) throws
    {
        let pipeline = try gpu.pipeline("shorten", in: "Matching")
        let directions = try gpu.upload(basis.directions, as: "descriptorBasis")
        try gpu.run("shorten") {
            try $0.compute { encoder in
                for photo in counts.indices where counts[photo] > 0
                {
                    encoder.set(
                        pipeline, [0: exact, 1: directions, 3: short],
                        offsets: [0: exactOffset(ofPhoto: photo), 3: shortOffset(ofPhoto: photo)])
                    encoder.setValue(basis.count, index: 2)
                    encoder.dispatch(threads: counts[photo])
                }
            }
        }
    }
}
