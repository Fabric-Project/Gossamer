import simd

/// Features of a photo by where they are, to find those near a place
struct FeatureGrid
{
    private static let cell: Float = 32

    private let positions: [SIMD2<Float>]
    private let columns: Int, rows: Int
    /// Per cell, which features are in it
    private var cells: [[Int32]]

    init(_ positions: [SIMD2<Float>], width: Int, height: Int)
    {
        self.positions = positions
        columns = width / Int(Self.cell) + 1
        rows = height / Int(Self.cell) + 1
        cells = [[Int32]](repeating: [], count: columns * rows)
        for (feature, position) in positions.enumerated()
        {
            let column = min(max(Int(position.x / Self.cell), 0), columns - 1)
            let row = min(max(Int(position.y / Self.cell), 0), rows - 1)
            cells[row * columns + column].append(Int32(feature))
        }
    }

    /// Calls `body` with each feature closer than `reach`.
    func near(_ place: SIMD2<Float>, _ reach: Float, _ body: (Int) -> Void)
    {
        let low = ((place - reach) / Self.cell).rounded(.down)
        let high = ((place + reach) / Self.cell).rounded(.down)
        guard low.x < Float(columns), low.y < Float(rows), high.x >= 0, high.y >= 0 else
        {
            return
        }
        for row in Int(max(low.y, 0))...Int(min(high.y, Float(rows - 1)))
        {
            for column in Int(max(low.x, 0))...Int(min(high.x, Float(columns - 1)))
            {
                for feature in cells[row * columns + column] where simd_distance(positions[Int(feature)], place) < reach
                {
                    body(Int(feature))
                }
            }
        }
    }
}
