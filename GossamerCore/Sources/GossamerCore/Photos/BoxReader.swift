/// Finds the boxes that make up a movie file, which may hold others.
struct BoxReader
{
    let bytes: [UInt8]

    /// The boxes one after another in a range
    func list(_ range: Range<Int>) -> [Projection.Box]
    {
        var result: [Projection.Box] = []
        var at = range.lowerBound
        while at < range.upperBound, let box = Projection.Box(bytes, at, limit: UInt64(range.upperBound - at))
        {
            result.append(box)
            at += box.size
        }
        return result
    }

    /// The first box with the first name of `path`, in which it looks for the next one
    func find(_ path: [String], in range: Range<Int>) -> Projection.Box?
    {
        guard let box = list(range).first(where: { $0.name == path[0] }) else
        {
            return nil
        }
        return path.count == 1 ? box : find(Array(path.dropFirst()), in: box.inside)
    }
}
