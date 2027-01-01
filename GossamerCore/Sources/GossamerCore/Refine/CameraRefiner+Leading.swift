import Foundation
import simd

extension CameraRefiner
{
    /// The points seen in the most photos, until each photo has `perPhoto` of them, and each two photos that share points have `perPair`.
    /// That is enough to solve roughly. Where photos hardly overlap, the few points that tie them together stay.
    static func leading(_ points: [(Track, SIMD3<Float>)], perPhoto: Int32 = 200, perPair: Int32 = 10) -> [(Track, SIMD3<Float>)]
    {
        var photos: [Int] = [] // Of all points, one after another, for going through the tracks themselves takes longer than the choice
        var starts = [0]
        photos.reserveCapacity(points.count * 8)
        starts.reserveCapacity(points.count + 1)
        for (track, _) in points
        {
            for observation in track.observations
            {
                photos.append(observation.photo)
            }
            starts.append(photos.count)
        }
        var counts = PhotoCounts(photoCount: (photos.max() ?? -1) + 1)
        var chosen: [Int] = []
        for index in longestFirst(starts)
        {
            let own = photos[starts[index]..<starts[index + 1]]
            if counts.isShort(own, perPhoto: perPhoto, perPair: perPair)
            {
                counts.add(own)
                chosen.append(index)
            }
        }
        return chosen.sorted().map { points[$0] }
    }

    /// Those of one length stay in the order given.
    private static func longestFirst(_ starts: [Int]) -> [Int]
    {
        let lengths = zip(starts.dropFirst(), starts).map { $0 - $1 }
        let longest = lengths.max() ?? 0
        return RadixOrder(codes: lengths.map { UInt64(longest - $0) }).sorted()
    }
}
