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
    /// One record for each feature of the first photo in either direction
    var recordCount: Int { 2 * firstCount }
    /// For the shaders
    var size: SIMD2<UInt32> { SIMD2(UInt32(firstCount), UInt32(secondCount)) }

    /// In bytes. Forward records tell the best feature of the second photo, backward ones what that likes best in the first.
    var forwardRecordOffset: Int { firstRecord * MemoryLayout<SimilarityRecord>.stride }
    var backwardRecordOffset: Int { (firstRecord + firstCount) * MemoryLayout<SimilarityRecord>.stride }
}
