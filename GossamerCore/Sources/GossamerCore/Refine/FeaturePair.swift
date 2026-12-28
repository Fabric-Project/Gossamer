/// Two photos to compare, and where the results go.
struct FeaturePair
{
    let firstPhoto: Int
    let secondPhoto: Int
    /// How many features each photo has
    let firstCount: Int
    let secondCount: Int
    /// Index of the pair's first `SimilarityRecord` among those of its batch
    let firstRecord: Int

    var isEmpty: Bool { firstCount == 0 || secondCount == 0 }
    /// One record for each feature of either photo
    var recordCount: Int { firstCount + secondCount }
    /// For the shaders
    var size: SIMD2<UInt32> { SIMD2(UInt32(firstCount), UInt32(secondCount)) }

    /// In bytes. The records of the first photo's features come first, then those of the second's.
    var recordOffset: Int { firstRecord * MemoryLayout<SimilarityRecord>.stride }

    /// The features are compared in tiles.
    var tilesDown: Int { FeatureDescriptorBuffer.tileCount(firstCount) }
    var tilesAcross: Int { FeatureDescriptorBuffer.tileCount(secondCount) }
}
