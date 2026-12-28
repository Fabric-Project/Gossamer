/// Finds sets of photos that hold together: each sees at least `needed` points that two others in the set also see.
struct RigidGroupFinder
{
    /// Per point, the photos that see it
    let photosOfPoint: [[Int]]
    /// Per photo, the points it sees
    let pointsOfPhoto: [[Int]]
    let needed: Int

    init(_ photoCount: Int, _ photosOfPoint: [[Int]], needed: Int)
    {
        self.photosOfPoint = photosOfPoint
        self.needed = needed
        var pointsOfPhoto = [[Int]](repeating: [], count: photoCount)
        for (point, photos) in photosOfPoint.enumerated()
        {
            for photo in photos
            {
                pointsOfPhoto[photo].append(point)
            }
        }
        self.pointsOfPhoto = pointsOfPhoto
    }

    /// Largest first
    func groups() -> [Set<Int>]
    {
        var groups: [Set<Int>] = []
        var tried = Set<Int>()
        // Start from the photo that sees most, with the one it shares most points with.
        for photo in pointsOfPhoto.indices.sorted(by: { pointsOfPhoto[$0].count > pointsOfPhoto[$1].count }) where !tried.contains(photo)
        {
            guard let partner = partner(of: photo) else
            {
                continue
            }
            let group = group(photo, partner)
            tried.formUnion(group)
            if group.count >= 3
            {
                groups.append(group)
            }
        }
        return groups.sorted { $0.count > $1.count }
    }

    private func partner(of photo: Int) -> Int?
    {
        var common = [Int](repeating: 0, count: pointsOfPhoto.count)
        for point in pointsOfPhoto[photo]
        {
            for other in photosOfPoint[point] where other != photo
            {
                common[other] += 1
            }
        }
        let best = common.indices.max { common[$0] < common[$1] }
        return best.flatMap { common[$0] >= needed ? $0 : nil }
    }

    /// Everything that two photos hold in place, and what that holds, and so on.
    private func group(_ first: Int, _ second: Int) -> Set<Int>
    {
        var group = Set<Int>()
        /// Per point, how many of the group see it
        var views = [Int](repeating: 0, count: photosOfPoint.count)
        /// Per photo, how many points it sees that two of the group do
        var fixed = [Int](repeating: 0, count: pointsOfPhoto.count)
        var next = [first, second]
        while let photo = next.popLast()
        {
            guard group.insert(photo).inserted else
            {
                continue
            }
            for point in pointsOfPhoto[photo]
            {
                views[point] += 1
                if views[point] == 2
                {
                    next += photosHeld(by: point, besides: group, &fixed)
                }
            }
        }
        return group
    }

    /// Photos that `point` is the last one missing for.
    private func photosHeld(by point: Int, besides group: Set<Int>, _ fixed: inout [Int]) -> [Int]
    {
        var held: [Int] = []
        for photo in photosOfPoint[point] where !group.contains(photo)
        {
            fixed[photo] += 1
            if fixed[photo] == needed
            {
                held.append(photo)
            }
        }
        return held
    }
}
