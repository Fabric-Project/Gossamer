import simd

extension PoseTracker
{
    /// How clear a corner has to be
    private static let leastStrength: Float = 150

    /// Adds corners where there are none yet.
    mutating func find(_ frame: Frame, _ pose: inout Pose)
    {
        let columns = frame.picture.width / Self.cell
        let rows = frame.picture.height / Self.cell
        let taken = spread(columns, rows)
        let near = corners.map { 1 / $0.nearness }.sorted()
        if near.count >= 20
        {
            pose.distance = near[near.count / 2]
        }
        guard corners.count < Self.wanted * 3 / 4 else
        {
            return
        }
        let found = taken.indices.filter { !taken[$0] }.compactMap {
            Self.strongest(frame.picture, column: $0 % columns, row: $0 / columns)
        }
        add(found, frame, pose)
        if near.count < 20, corners.count >= 20
        {
            let all = corners.map { 1 / $0.nearness }.sorted()
            pose.distance = all[all.count / 2]
        }
    }

    /// Leaves at most one corner per square, and tells which squares have one.
    private mutating func spread(_ columns: Int, _ rows: Int) -> [Bool]
    {
        var taken = [Bool](repeating: false, count: columns * rows)
        corners = corners.filter { corner in
            let k = min(Int(corner.at.y) / Self.cell, rows - 1) * columns + min(Int(corner.at.x) / Self.cell, columns - 1)
            defer { taken[k] = true }
            return !taken[k]
        }
        return taken
    }

    /// The strongest first, as far away as most others, or half or twice that
    private mutating func add(_ found: [(at: SIMD2<Float>, strength: Float)], _ frame: Frame, _ pose: Pose)
    {
        let back = pose.turn.transpose
        let nearness = 1 / pose.distance
        for new in found.sorted(by: { $0.strength > $1.strength }).prefix(Self.wanted - corners.count)
        {
            let ray = back * SIMD3((new.at - frame.center) / frame.focal, 1)
            corners.append(
                Corner(at: new.at, origin: pose.place, ray: ray, nearness: nearness, doubt: pow(0.5 * nearness, 2), measured: pose.place))
        }
    }

    private static func strongest(_ picture: GrayPicture, column: Int, row: Int) -> (at: SIMD2<Float>, strength: Float)?
    {
        let across = stride(from: max(column * cell, 8), to: min((column + 1) * cell, picture.width - 9), by: 2)
        let down = stride(from: max(row * cell, 8), to: min((row + 1) * cell, picture.height - 9), by: 2)
        var best: (at: SIMD2<Float>, strength: Float) = (.zero, leastStrength)
        picture.pixels[0].withUnsafeBufferPointer { pixels in
            for y in down
            {
                for x in across
                {
                    let strength = strength(pixels, y * picture.width + x, picture.width)
                    if strength > best.strength
                    {
                        best = (SIMD2(Float(x), Float(y)), strength)
                    }
                }
            }
        }
        return best.strength > leastStrength ? best : nil
    }

    /// How much brightness changes around a pixel in the direction in which it changes least
    @inline(__always) private static func strength(_ pixels: UnsafeBufferPointer<UInt8>, _ middle: Int, _ width: Int) -> Float
    {
        var a = 0
        var b = 0
        var c = 0
        for v in stride(from: -3, through: 3, by: 2)
        {
            for u in stride(from: -3, through: 3, by: 2)
            {
                let k = middle + v * width + u
                let gx = Int(pixels[k + 1]) - Int(pixels[k - 1])
                let gy = Int(pixels[k + width]) - Int(pixels[k - width])
                a += gx * gx
                b += gx * gy
                c += gy * gy
            }
        }
        let across = Float(a - c)
        let both = Float(2 * b)
        return (Float(a + c) - (across * across + both * both).squareRoot()) / 2
    }
}
