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

    /// How many pairs the GPU compares side by side. One alone leaves it partly idle while its last tiles finish.
    let places: Int
    private static let mostPlaces = 4
    /// Enough for `mostPlaces` pairs of photos with 8192 features. Larger ones keep the GPU busy with fewer.
    private static let mostPartialBytes = 4 * 256 * 256 * bytesPerTile

    init(gpu: GPU, pairs: [FeaturePair], slot: Int) throws
    {
        let recordCount = pairs.map(\.recordCount).reduce(0, +)
        let mostTiles = pairs.map { $0.tilesDown * $0.tilesAcross }.max() ?? 0

        records = try gpu.buffer("matches.\(slot)", length: recordCount * MemoryLayout<SimilarityRecord>.stride)
        bytesPerPlace = mostTiles * Self.bytesPerTile
        let affordable = Self.mostPartialBytes / max(bytesPerPlace, 1)
        places = max(1, min(Self.mostPlaces, affordable, pairs.count { !$0.isEmpty }))
        partials = try gpu.buffer("partialMatches", length: places * bytesPerPlace)
    }

    func partialOffset(ofPlace place: Int) -> Int
    {
        place * bytesPerPlace
    }
}
