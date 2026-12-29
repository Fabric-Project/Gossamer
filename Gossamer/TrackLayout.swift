import Foundation

/// Where the rows of the timeline are, from its top. Those of one movie are close together, in a frame of their own.
struct TrackLayout
{
    /// The rows of one movie, and where the frame around them is
    struct Group: Hashable
    {
        let rows: Range<Int>
        let top, height: Double
    }

    /// Of a row. Rows that don't fit are scrolled to, as lower ones would show too little.
    let height: Double
    let groups: [Group]
    /// Where each row begins
    let tops: [Double]
    let bottom: Double

    static let ruler = 24.0
    /// Where the first frame begins, a little below the ruler
    static let start = ruler + 10
    private static let gap = 6.0, padding = 6.0, groupGap = 10.0, heights = 72.0...130.0

    /// `movies` has the file of each row, and `room` is as high as all can be without scrolling.
    init(_ movies: [URL], room: Double)
    {
        let starts = movies.indices.filter { $0 == 0 || movies[$0] != movies[$0 - 1] }
        let ranges = zip(starts, starts.dropFirst() + [movies.count]).map { $0..<$1 }
        let between = ranges.reduce(0.0) { $0 + 2 * Self.padding + Double($1.count - 1) * Self.gap + Self.groupGap }
        let height = min(max((room - Self.start - between) / Double(max(movies.count, 1)), Self.heights.lowerBound), Self.heights.upperBound)
        var y = Self.start
        var groups: [Group] = []
        var tops: [Double] = []
        for rows in ranges
        {
            tops += rows.indices.map { y + Self.padding + Double($0 - rows.lowerBound) * (height + Self.gap) }
            let whole = 2 * Self.padding + Double(rows.count) * (height + Self.gap) - Self.gap
            groups.append(Group(rows: rows, top: y, height: whole))
            y += whole + Self.groupGap
        }
        self.height = height
        self.groups = groups
        self.tops = tops
        bottom = y
    }

    /// The row at `y`, or the one above if that is between two
    func row(at y: Double) -> Int
    {
        max(tops.lastIndex { $0 <= y } ?? 0, 0)
    }
}
