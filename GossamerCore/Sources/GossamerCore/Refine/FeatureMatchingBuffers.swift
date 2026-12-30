import Metal

/// What the GPU needs to compare a batch of photo pairs
struct FeatureMatchingBuffers
{
    /// The best and the runner-up of each row and column of a tile, 4 bytes each
    private static let bytesPerTile = 2 * FeatureDescriptorBuffer.featuresPerTile * 8

    /// See `FeaturePair` for where each pair has its own. Batches with another slot have others.
    let records: MTLBuffer
    /// What single tiles found. Has `places`, with which pairs take turns.
    let partials: MTLBuffer
    private let bytesPerPlace: Int

    /// How many pairs the GPU may compare side by side. One alone leaves it partly idle while its last tiles finish.
    static let places = 4

    init(gpu: GPU, pairs: [FeaturePair], slot: Int) throws
    {
        let recordCount = pairs.map(\.recordCount).reduce(0, +)
        let mostTiles = pairs.map { $0.tilesDown * $0.tilesAcross }.max() ?? 0

        records = try gpu.buffer("matches.\(slot)", length: recordCount * MemoryLayout<SimilarityRecord>.stride)
        bytesPerPlace = mostTiles * Self.bytesPerTile
        partials = try gpu.buffer("partialMatches", length: Self.places * bytesPerPlace)
    }

    func partialOffset(ofPlace place: Int) -> Int
    {
        place * bytesPerPlace
    }
}
