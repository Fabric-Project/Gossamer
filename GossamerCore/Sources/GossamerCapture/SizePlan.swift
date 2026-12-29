/// Which picture sizes to try, when a phone may be too weak for the wanted ones.
enum SizePlan
{
    /// The first one sees the whole sensor (4:3) and is binned, so that it costs little.
    static let usual = [
        PictureSize(1920, 1440), PictureSize(1920, 1080), PictureSize(1440, 1080), PictureSize(1280, 960), PictureSize(1280, 720),
        PictureSize(640, 480)
    ]

    /// One size for each camera in every try. The first try is what is wanted. After that, the camera with the largest pictures gives way,
    /// and the second one before the main one.
    static func tries(wanted: [PictureSize?], offered: [[PictureSize]]) -> [[PictureSize]]
    {
        var ladders = zip(wanted, offered).map { ladder(from: $0 ?? usual[0], offered: $1) }
        guard ladders.allSatisfy({ !$0.isEmpty }) else
        {
            return []
        }
        var result = [ladders.map { $0[0] }]
        while let i = nextToShrink(ladders)
        {
            ladders[i].removeFirst()
            result.append(ladders.map { $0[0] })
        }
        return result
    }

    private static func nextToShrink(_ ladders: [[PictureSize]]) -> Int?
    {
        ladders.indices.filter { ladders[$0].count > 1 }.max { ladders[$0][0].pixels <= ladders[$1][0].pixels }
    }

    /// The size nearest to the wanted one, then smaller ones: every one above the usual sizes, and those of the usual ones that the camera has.
    private static func ladder(from wanted: PictureSize, offered: [PictureSize]) -> [PictureSize]
    {
        guard let first = wanted.nearest(in: offered) else
        {
            return []
        }
        let known = Set(usual.compactMap { $0.nearest(in: offered) })
        let smaller = Set(offered).filter { $0.pixels < first.pixels && ($0.pixels > usual[0].pixels || known.contains($0)) }
        return [first] + smaller.sorted { ($0.pixels, $0.width) > ($1.pixels, $1.width) }
    }
}
