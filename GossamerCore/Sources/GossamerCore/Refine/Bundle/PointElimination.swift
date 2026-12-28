import simd

/// Adds up the equations for poses and lenses, point by point. Each point is taken out of them right away (Schur complement).
///
/// Keeps its arrays from one point to the next, for there are too many points to ask for memory each time.
struct PointElimination
{
    /// How a pose and the point depend on each other
    private typealias PoseBlock = (turn: simd_double3x3, shift: simd_double3x3, center: simd_double3x3)
    /// How a lens and the point do, one column per lens value
    private typealias LensBlock = (at: Int, rows: simd_double4x3)

    private let matrix: UnsafeMutableBufferPointer<Double>
    private let right: UnsafeMutableBufferPointer<Double>
    /// Rows and columns of the matrix
    private let count: Int
    private let shifts: Bool

    /// Of the point at hand
    private var rows: [ObservationRow] = []
    /// Per row, where the unknowns of its pose and lens begin
    private var poses: [Int] = []
    private var lenses: [Int] = []
    private var poseBlocks: [PoseBlock] = []
    /// Most points are seen through one lens.
    private var lensBlocks: [LensBlock] = []
    private var solvedLensBlocks: [LensBlock] = []

    init(_ matrix: UnsafeMutableBufferPointer<Double>, _ right: UnsafeMutableBufferPointer<Double>, shifts: Bool)
    {
        self.matrix = matrix
        self.right = right
        count = right.count
        self.shifts = shifts
    }

    /// Begins with a new point.
    mutating func clear()
    {
        rows.removeAll(keepingCapacity: true)
        poses.removeAll(keepingCapacity: true)
        lenses.removeAll(keepingCapacity: true)
        poseBlocks.removeAll(keepingCapacity: true)
        lensBlocks.removeAll(keepingCapacity: true)
        solvedLensBlocks.removeAll(keepingCapacity: true)
    }

    mutating func append(_ row: ObservationRow, pose: Int, lens: Int)
    {
        rows.append(row)
        poses.append(pose)
        lenses.append(lens)
    }

    /// Adds the rows since `clear`, without their point.
    mutating func finishPoint(damping: Double)
    {
        guard let point = PointBlock(rows, damping: damping) else
        {
            return
        }
        for index in rows.indices
        {
            addRow(rows[index], poses[index], lenses[index])
        }
        for block in lensBlocks
        {
            solvedLensBlocks.append((block.at, point.inverse * block.rows))
        }
        let solved = point.inverse * point.gradient
        for index in poseBlocks.indices
        {
            subtractFromPose(poseBlocks[index], poses[index], point.inverse, solved)
        }
        for block in lensBlocks
        {
            subtractFromLens(block, solved)
        }
    }

    private mutating func addRow(_ row: ObservationRow, _ pose: Int, _ lens: Int)
    {
        if !lensBlocks.contains(where: { $0.at == lens })
        {
            lensBlocks.append((lens, simd_double4x3(0)))
        }
        addPose(row, pose)
        if shifts
        {
            addCenter(row, pose, lens)
        }
        addLens(row, pose, lens)
        add(-row.gradient(row.turn), pose)
        add(-row.gradient(row.shift), pose + 3)
        poseBlocks.append(
            (
                ObservationRow.outer(row.turn, row.point), ObservationRow.outer(row.shift, row.point),
                ObservationRow.outer(row.center, row.point)
            ))
    }

    private func addPose(_ row: ObservationRow, _ pose: Int)
    {
        let turnShift = ObservationRow.outer(row.turn, row.shift)
        add(ObservationRow.outer(row.turn, row.turn), pose, pose)
        add(turnShift, pose, pose + 3)
        add(turnShift.transpose, pose + 3, pose)
        add(ObservationRow.outer(row.shift, row.shift), pose + 3, pose + 3)
    }

    private func addCenter(_ row: ObservationRow, _ pose: Int, _ lens: Int)
    {
        add(ObservationRow.outer(row.center, row.turn), pose + 6, pose, height: 2)
        add(ObservationRow.outer(row.center, row.shift), pose + 6, pose + 3, height: 2)
        add(ObservationRow.outer(row.center, row.center), pose + 6, pose + 6, height: 2, width: 2)
        add(-row.gradient(row.center), pose + 6, height: 2)
        for value in 0..<4
        {
            for k in 0..<2
            {
                matrix[(pose + 6 + k) * count + lens + value] += row.center.0[k] * row.lens.0[value] + row.center.1[k] * row.lens.1[value]
            }
        }
    }

    private mutating func addLens(_ row: ObservationRow, _ pose: Int, _ lens: Int)
    {
        let own = lensBlocks.firstIndex { $0.at == lens }!
        for value in 0..<4
        {
            let x = row.lens.0[value]
            let y = row.lens.1[value]
            for k in 0..<3
            {
                matrix[(pose + k) * count + lens + value] += row.turn.0[k] * x + row.turn.1[k] * y
                matrix[(pose + 3 + k) * count + lens + value] += row.shift.0[k] * x + row.shift.1[k] * y
            }
            for k in 0..<4
            {
                matrix[(lens + value) * count + lens + k] += x * row.lens.0[k] + y * row.lens.1[k]
            }
            right[lens + value] -= x * row.error.x + y * row.error.y
            lensBlocks[own].rows[value] += x * row.point.0 + y * row.point.1
        }
    }

    /// Takes what the point explains out of the equations of one pose.
    private func subtractFromPose(_ block: PoseBlock, _ pose: Int, _ inverse: simd_double3x3, _ solved: SIMD3<Double>)
    {
        let solvedBlock = (turn: block.turn * inverse, shift: block.shift * inverse, center: block.center * inverse)
        for index in poseBlocks.indices where poses[index] <= pose
        { // The solver reads only the lower half
            subtractPosePair(solvedBlock, pose, poseBlocks[index], poses[index])
        }
        for lens in solvedLensBlocks
        {
            subtractPoseLens(block, pose, lens)
        }
        add(block.turn * solved, pose)
        add(block.shift * solved, pose + 3)
        if shifts
        {
            add(block.center * solved, pose + 6, height: 2)
        }
    }

    private func subtractPosePair(_ solved: PoseBlock, _ pose: Int, _ other: PoseBlock, _ otherPose: Int)
    {
        let turn = other.turn.transpose
        let shift = other.shift.transpose
        add(-(solved.turn * turn), pose, otherPose)
        add(-(solved.turn * shift), pose, otherPose + 3)
        add(-(solved.shift * turn), pose + 3, otherPose)
        add(-(solved.shift * shift), pose + 3, otherPose + 3)
        guard shifts else
        {
            return
        }
        let center = other.center.transpose
        add(-(solved.center * turn), pose + 6, otherPose, height: 2)
        add(-(solved.center * shift), pose + 6, otherPose + 3, height: 2)
        add(-(solved.center * center), pose + 6, otherPose + 6, height: 2, width: 2)
        add(-(solved.turn * center), pose, otherPose + 6, width: 2)
        add(-(solved.shift * center), pose + 3, otherPose + 6, width: 2)
    }

    private func subtractPoseLens(_ block: PoseBlock, _ pose: Int, _ lens: LensBlock)
    {
        for value in 0..<4
        {
            let turn = block.turn * lens.rows[value]
            let shift = block.shift * lens.rows[value]
            for k in 0..<3
            {
                matrix[(pose + k) * count + lens.at + value] -= turn[k]
                matrix[(pose + 3 + k) * count + lens.at + value] -= shift[k]
            }
            guard shifts else
            {
                continue
            }
            let center = block.center * lens.rows[value]
            for k in 0..<2
            {
                matrix[(pose + 6 + k) * count + lens.at + value] -= center[k]
            }
        }
    }

    /// Takes what the point explains out of the equations of one lens.
    private func subtractFromLens(_ block: LensBlock, _ solved: SIMD3<Double>)
    {
        for value in 0..<4
        {
            for other in solvedLensBlocks
            {
                for k in 0..<4
                {
                    matrix[(block.at + value) * count + other.at + k] -= simd_dot(block.rows[value], other.rows[k])
                }
            }
            right[block.at + value] += simd_dot(block.rows[value], solved)
        }
    }

    private func add(_ block: simd_double3x3, _ row: Int, _ column: Int, height: Int = 3, width: Int = 3)
    {
        for r in 0..<height
        {
            for c in 0..<width
            {
                matrix[(row + r) * count + column + c] += block[c][r]
            }
        }
    }

    private func add(_ block: SIMD3<Double>, _ row: Int, height: Int = 3)
    {
        for k in 0..<height
        {
            right[row + k] += block[k]
        }
    }
}
