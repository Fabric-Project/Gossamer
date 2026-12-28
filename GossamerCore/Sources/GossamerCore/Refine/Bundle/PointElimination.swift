import simd

/// Adds up the equations for poses and lenses, point by point. Each point is taken out of them right away (Schur complement).
///
/// Keeps its arrays from one point to the next, for there are too many points to ask for memory each time. This is where solving spends most of its time, so
/// it handles all unknowns of a pose at once.
struct PointElimination
{
    /// One number per unknown of a pose: turn, shift, and center. The center's are 0 if it isn't solved for.
    private typealias PoseValues = SIMD8<Double>
    /// How a pose and the point depend on each other, one column per coordinate of the point
    private typealias PoseBlock = (x: PoseValues, y: PoseValues, z: PoseValues)
    /// How a lens and the point do
    private typealias LensBlock = (at: Int, x: SIMD4<Double>, y: SIMD4<Double>, z: SIMD4<Double>)

    /// See `NormalSums`
    private let pairs: UnsafeMutablePointer<Double>
    private let lensColumns: UnsafeMutablePointer<Double>
    private let right: UnsafeMutablePointer<Double>
    private let poseUnknowns: Int
    private let lensUnknowns: Int
    /// Unknowns per pose
    private let size: Int

    /// Of the point at hand
    private var sums = PointSums()
    /// The first `poses.count` are the point's. The others are left from points before, for rows are large to make anew.
    private var rows: [ObservationRow] = []
    /// Per row, the number of its pose, and where the unknowns of its lens begin among those of all lenses
    private var poses: [Int] = []
    private var lenses: [Int] = []
    private var poseBlocks: [PoseBlock] = []
    /// The same, times the inverse of the point's own equations
    private var solvedBlocks: [PoseBlock] = []
    /// Most points are seen through one lens.
    private var lensBlocks: [LensBlock] = []
    private var solvedLensBlocks: [LensBlock] = []

    /// Only valid within `body`
    static func add(to sums: NormalSums, _ body: (inout PointElimination) -> Void)
    {
        sums.pairs.withUnsafeMutableBufferPointer { pairs in
            sums.lenses.withUnsafeMutableBufferPointer { lenses in
                sums.right.withUnsafeMutableBufferPointer { right in
                    var elimination = PointElimination(sums, pairs.baseAddress!, lenses.baseAddress!, right.baseAddress!)
                    body(&elimination)
                }
            }
        }
    }

    private init(
        _ sums: NormalSums, _ pairs: UnsafeMutablePointer<Double>, _ lensColumns: UnsafeMutablePointer<Double>,
        _ right: UnsafeMutablePointer<Double>
    )
    {
        self.pairs = pairs
        self.lensColumns = lensColumns
        self.right = right
        poseUnknowns = sums.poseUnknowns
        lensUnknowns = sums.lensUnknowns
        size = sums.size
    }

    /// Begins with a new point.
    mutating func clear()
    {
        sums = PointSums()
        poses.removeAll(keepingCapacity: true)
        lenses.removeAll(keepingCapacity: true)
        poseBlocks.removeAll(keepingCapacity: true)
        solvedBlocks.removeAll(keepingCapacity: true)
        lensBlocks.removeAll(keepingCapacity: true)
        solvedLensBlocks.removeAll(keepingCapacity: true)
    }

    /// Adds an observation of the point, unless `fill` returns false.
    mutating func add(pose: Int, lens: Int, _ fill: (inout ObservationRow) -> Bool)
    {
        if rows.count == poses.count
        {
            rows.append(ObservationRow())
        }
        guard fill(&rows[poses.count]) else
        {
            return
        }
        sums.add(rows[poses.count])
        poses.append(pose)
        lenses.append(lens * 4)
    }

    /// Adds the observations since `clear`, without their point.
    mutating func finishPoint(damping: Double)
    {
        guard let point = PointBlock(sums, damping: damping) else
        {
            return
        }
        for index in poses.indices
        {
            addRow(index)
        }
        for block in lensBlocks
        {
            solvedLensBlocks.append(Self.solved(block, point.inverse))
        }
        let solved = point.inverse * point.gradient
        for block in poseBlocks
        {
            solvedBlocks.append(
                (Self.sum(block, point.inverse[0]), Self.sum(block, point.inverse[1]), Self.sum(block, point.inverse[2])))
        }
        subtractPosePairs()
        for index in poseBlocks.indices
        {
            subtractFromPose(poseBlocks[index], poses[index], solved)
        }
        for block in lensBlocks
        {
            subtractFromLens(block, solved)
        }
    }

    private mutating func addRow(_ index: Int)
    {
        let pose = poses[index]
        let lens = lenses[index]
        let row = rows[index]
        let across = values(row.turn.0, row.shift.0, row.center.0)
        let down = values(row.turn.1, row.shift.1, row.center.1)
        for k in 0..<size
        {
            addToPair(across * across[k] + down * down[k], NormalSums.pair(pose, pose), k)
            addToLenses(row.lens.0 * across[k] + row.lens.1 * down[k], pose * size + k, lens)
        }
        let pull = across * row.error.x + down * row.error.y
        for k in 0..<size
        {
            right[pose * size + k] -= pull[k]
        }
        addLens(row, lens)
        poseBlocks.append(
            (
                across * row.point.0.x + down * row.point.1.x, across * row.point.0.y + down * row.point.1.y,
                across * row.point.0.z + down * row.point.1.z
            ))
    }

    private func values(_ turn: SIMD3<Double>, _ shift: SIMD3<Double>, _ center: SIMD3<Double>) -> PoseValues
    {
        let solvesCenter = size == 8
        return PoseValues(turn.x, turn.y, turn.z, shift.x, shift.y, shift.z, solvesCenter ? center.x : 0, solvesCenter ? center.y : 0)
    }

    private mutating func addLens(_ row: ObservationRow, _ lens: Int)
    {
        for value in 0..<4
        {
            addToLenses(row.lens.0 * row.lens.0[value] + row.lens.1 * row.lens.1[value], poseUnknowns + lens + value, lens)
            right[poseUnknowns + lens + value] -= row.lens.0[value] * row.error.x + row.lens.1[value] * row.error.y
        }
        let index = lensBlocks.firstIndex { $0.at == lens } ?? lensBlocks.count
        if index == lensBlocks.count
        {
            lensBlocks.append((lens, .zero, .zero, .zero))
        }
        lensBlocks[index].x += row.lens.0 * row.point.0.x + row.lens.1 * row.point.1.x
        lensBlocks[index].y += row.lens.0 * row.point.0.y + row.lens.1 * row.point.1.y
        lensBlocks[index].z += row.lens.0 * row.point.0.z + row.lens.1 * row.point.1.z
    }

    private static func solved(_ block: LensBlock, _ inverse: simd_double3x3) -> LensBlock
    {
        func column(_ k: Int) -> SIMD4<Double>
        {
            simd_muladd(
                block.z, SIMD4(repeating: inverse[2][k]), simd_muladd(block.y, SIMD4(repeating: inverse[1][k]), block.x * inverse[0][k]))
        }
        return (block.at, column(0), column(1), column(2))
    }

    /// Takes what the point explains out of the equations of one pose.
    private func subtractFromPose(_ block: PoseBlock, _ pose: Int, _ solved: SIMD3<Double>)
    {
        for lens in solvedLensBlocks
        {
            subtractPoseLens(block, pose, lens)
        }
        let explained = Self.sum(block, solved)
        for k in 0..<size
        {
            right[pose * size + k] += explained[k]
        }
    }

    /// The columns of the block, each times one of the factors
    private static func sum(_ block: PoseBlock, _ factors: SIMD3<Double>) -> PoseValues
    {
        simd_muladd(
            block.z, PoseValues(repeating: factors.z),
            simd_muladd(block.y, PoseValues(repeating: factors.y), block.x * factors.x))
    }

    /// Takes what the point explains out of the equations of every two poses that see it. The innermost part of the solver
    private func subtractPosePairs()
    {
        let size = size
        let pairs = pairs
        poses.withUnsafeBufferPointer { poses in
            poseBlocks.withUnsafeBufferPointer { blocks in
                solvedBlocks.withUnsafeBufferPointer { solvedBlocks in
                    for index in poses.indices
                    {
                        for other in poses.indices where poses[other] <= poses[index]
                        { // The solver reads only the lower half
                            Self.addPair(
                                pairs + NormalSums.pair(poses[index], poses[other]), solvedBlocks.baseAddress! + index, blocks[other], size)
                        }
                    }
                }
            }
        }
    }

    @inline(__always)
    private static func addPair(
        _ target: UnsafeMutablePointer<Double>, _ solved: UnsafePointer<PoseBlock>, _ block: PoseBlock, _ size: Int
    )
    {
        // Three columns of 8 numbers
        let solved = UnsafeRawPointer(solved).assumingMemoryBound(to: Double.self)
        for k in 0..<size
        {
            let at = UnsafeMutableRawPointer(target + k * 8)
            var values = at.loadUnaligned(as: PoseValues.self)
            values = simd_muladd(block.x, PoseValues(repeating: -solved[k]), values)
            values = simd_muladd(block.y, PoseValues(repeating: -solved[8 + k]), values)
            values = simd_muladd(block.z, PoseValues(repeating: -solved[16 + k]), values)
            at.storeBytes(of: values, as: PoseValues.self)
        }
    }

    private func subtractPoseLens(_ block: PoseBlock, _ pose: Int, _ lens: LensBlock)
    {
        for k in 0..<size
        {
            let x = lens.x * block.x[k]
            let xy = simd_muladd(lens.y, SIMD4(repeating: block.y[k]), x)
            addToLenses(-simd_muladd(lens.z, SIMD4(repeating: block.z[k]), xy), pose * size + k, lens.at)
        }
    }

    /// Takes what the point explains out of the equations of one lens.
    private func subtractFromLens(_ block: LensBlock, _ solved: SIMD3<Double>)
    {
        for value in 0..<4
        {
            for other in solvedLensBlocks
            {
                addToLenses(
                    -(other.x * block.x[value] + other.y * block.y[value] + other.z * block.z[value]), poseUnknowns + block.at + value,
                    other.at)
            }
            right[poseUnknowns + block.at + value] += simd_dot(SIMD3(block.x[value], block.y[value], block.z[value]), solved)
        }
    }

    private func addToPair(_ values: PoseValues, _ pair: Int, _ row: Int)
    {
        let at = UnsafeMutableRawPointer(pairs + pair + row * 8)
        at.storeBytes(of: at.loadUnaligned(as: PoseValues.self) + values, as: PoseValues.self)
    }

    private func addToLenses(_ values: SIMD4<Double>, _ row: Int, _ lens: Int)
    {
        let at = UnsafeMutableRawPointer(lensColumns + row * lensUnknowns + lens)
        at.storeBytes(of: at.loadUnaligned(as: SIMD4<Double>.self) + values, as: SIMD4<Double>.self)
    }
}
