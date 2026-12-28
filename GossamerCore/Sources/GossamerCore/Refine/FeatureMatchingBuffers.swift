import Metal

/// What the GPU needs to compare a batch of photo pairs
struct FeatureMatchingBuffers
{
    /// The best and the runner-up of each row and column of a tile, 4 bytes each
    private static let bytesPerTile = 2 * FeatureDescriptorBuffer.featuresPerTile * 8

    /// See `FeaturePair` for where each pair has its own.
    let records: MTLBuffer
    /// What single tiles found. Pairs take turns with it.
    let partials: MTLBuffer

    init(gpu: GPU, pairs: [FeaturePair]) throws
    {
        let recordCount = pairs.map(\.recordCount).reduce(0, +)
        let mostTiles = pairs.map { $0.tilesDown * $0.tilesAcross }.max() ?? 0

        records = try gpu.buffer("matches", length: recordCount * MemoryLayout<SimilarityRecord>.stride)
        partials = try gpu.buffer("partialMatches", length: mostTiles * Self.bytesPerTile)
    }
}
