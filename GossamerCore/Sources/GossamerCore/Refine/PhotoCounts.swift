/// How many points each photo has, and each two photos share.
struct PhotoCounts
{
    private let photoCount: Int
    private var ofPhoto: [Int32]
    /// At the first photo times `photoCount`, plus the second, both ways around
    private var ofPair: [Int32]

    init(photoCount: Int)
    {
        self.photoCount = photoCount
        ofPhoto = [Int32](repeating: 0, count: photoCount)
        ofPair = [Int32](repeating: 0, count: photoCount * photoCount)
    }

    /// Whether any of these photos has fewer points than `perPhoto`, or any two of them share fewer than `perPair`
    func isShort(_ photos: ArraySlice<Int>, perPhoto: Int32, perPair: Int32) -> Bool
    {
        for (place, first) in zip(photos.indices, photos)
        {
            if ofPhoto[first] < perPhoto
            {
                return true
            }
            for second in photos[(place + 1)...] where ofPair[first * photoCount + second] < perPair
            {
                return true
            }
        }
        return false
    }

    /// Counts a point seen in these photos.
    mutating func add(_ photos: ArraySlice<Int>)
    {
        for (place, first) in zip(photos.indices, photos)
        {
            ofPhoto[first] += 1
            for second in photos[(place + 1)...]
            {
                ofPair[first * photoCount + second] += 1
                ofPair[second * photoCount + first] += 1
            }
        }
    }
}
