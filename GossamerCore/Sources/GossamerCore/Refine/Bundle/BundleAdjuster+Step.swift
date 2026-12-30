import Accelerate
import Foundation
import GossamerTracking
import simd

extension BundleAdjuster
{
    private var poseUnknowns: Int { state.poses.count * size }

    /// The state after one step, or nil if the equations can't be solved with this little damping.
    func step(_ scale: Double, _ damping: Double, _ sums: [NormalSums]) -> State?
    {
        let count = poseUnknowns + state.lenses.count * 4
        _ = split { chunk, points in
            sumEquations(points, sums[chunk], scale, damping)
        }
        addUp(sums.dropFirst().map(\.pairs), to: &sums[0].pairs)
        addUp(sums.dropFirst().map(\.lenses), to: &sums[0].lenses)
        addUp(sums.dropFirst().map(\.right), to: &sums[0].right)
        var matrix = sums[0].matrix()
        var right = sums[0].right
        holdUnknowns(&matrix, &right, count, scale)
        // Position, rotation and size of the whole scene are free; damping holds them.
        for i in 0..<count
        {
            matrix[i * count + i] += damping * matrix[i * count + i] + 1e-9
        }
        guard solveSymmetric(&matrix, &right, count), var next = moved(by: right) else
        {
            return nil
        }
        next.points = movedPoints(by: right, scale, damping)
        return next
    }

    private func sumEquations(_ points: Range<Int>, _ sums: NormalSums, _ scale: Double, _ damping: Double)
    {
        sums.clear()
        PointElimination.add(to: sums) { elimination in
            for point in points
            {
                elimination.clear()
                for observation in starts[point]..<starts[point + 1]
                {
                    let photo = Int(photos[observation])
                    elimination.add(pose: rigOf[photo], lens: lensOf[photo]) {
                        fill(&$0, observation, state.points[point], scale: scale)
                    }
                }
                elimination.finishPoint(damping: damping)
            }
        }
    }

    /// Stretches that fit the cache, one after another, so that each is only fetched once.
    private func addUp(_ parts: [[Double]], to total: inout [Double])
    {
        total.withUnsafeMutableBufferPointer { total in
            nonisolated(unsafe) let start = total.baseAddress!
            concurrentChunks(total.count) { range in
                for part in parts
                {
                    part.withUnsafeBufferPointer {
                        let target = start + range.lowerBound
                        vDSP_vaddD(target, 1, $0.baseAddress! + range.lowerBound, 1, target, 1, vDSP_Length(range.count))
                    }
                }
            }
        }
    }

    /// Holds distortions and centers where photos say little about them.
    private func holdUnknowns(_ matrix: inout [Double], _ right: inout [Double], _ count: Int, _ scale: Double)
    {
        for lens in state.lenses.indices
        {
            for value in 2..<4
            {
                let i = poseUnknowns + lens * 4 + value
                let weight = scale * scale / (Self.usualBend * Self.usualBend)
                matrix[i * count + i] += weight
                if bends[lens]
                {
                    right[i] -= weight * state.lenses[lens][value]
                }
            }
        }
        guard shifts else
        {
            return
        }
        let weight = scale * scale / (usualShift * usualShift)
        for pose in state.poses.indices
        {
            for k in 0..<2
            {
                let i = pose * size + 6 + k
                matrix[i * count + i] += weight
                right[i] -= weight * (state.poses[pose].center[k] - usualCenters[rigLens[pose]][k])
            }
        }
    }

    /// The state with other lenses and poses, or nil if a focal length would be negative.
    private func moved(by solution: [Double]) -> State?
    {
        var next = state
        for lens in next.lenses.indices
        {
            for value in 0..<4
            {
                next.lenses[lens][value] += solution[poseUnknowns + lens * 4 + value]
            }
            guard next.lenses[lens].x > 0, next.lenses[lens].y > 0 else
            {
                return nil
            }
        }
        for index in next.poses.indices
        {
            let at = index * size
            let pose = state.poses[index]
            let r = turn(SIMD3(solution[at], solution[at + 1], solution[at + 2]))
            let shift = SIMD3(solution[at + 3], solution[at + 4], solution[at + 5])
            next.poses[index] = Pose(r: r * pose.r, t: r * pose.t + shift, center: pose.center)
            if shifts
            {
                next.poses[index].center += SIMD2(solution[at + 6], solution[at + 7])
            }
        }
        return next
    }

    /// Where the points go when poses and lenses change by `solution`.
    private func movedPoints(by solution: [Double], _ scale: Double, _ damping: Double) -> [SIMD3<Double>]
    {
        let count = state.points.count
        return [SIMD3<Double>](unsafeUninitializedCapacity: count) { buffer, filled in
            nonisolated(unsafe) let output = buffer
            concurrentChunks(count, size: 1024) { points in
                var row = ObservationRow()
                for point in points
                {
                    output.initializeElement(at: point, to: movedPoint(point, by: solution, scale, damping, &row))
                }
            }
            filled = count
        }
    }

    /// `row` is only here to be reused.
    private func movedPoint(_ point: Int, by solution: [Double], _ scale: Double, _ damping: Double, _ row: inout ObservationRow)
        -> SIMD3<Double>
    {
        let position = state.points[point]
        var sums = PointSums()
        var pulls = SIMD3<Double>.zero
        for observation in starts[point]..<starts[point + 1] where fill(&row, observation, position, scale: scale)
        {
            sums.add(row)
            pulls += pull(row, Int(photos[observation]), solution)
        }
        guard let block = PointBlock(sums, damping: damping) else
        {
            return position
        }
        return position - block.inverse * (block.gradient + pulls)
    }

    /// How much the change of a photo's pose and lens moves its point
    private func pull(_ row: borrowing ObservationRow, _ photo: Int, _ solution: [Double]) -> SIMD3<Double>
    {
        let at = rigOf[photo] * size
        let lens = poseUnknowns + lensOf[photo] * 4
        let lensChange = LensValues(solution[lens], solution[lens + 1], solution[lens + 2], solution[lens + 3])
        let turn = SIMD3(solution[at], solution[at + 1], solution[at + 2])
        let shift = SIMD3(solution[at + 3], solution[at + 4], solution[at + 5])
        let center = shifts ? SIMD3(solution[at + 6], solution[at + 7], 0) : .zero
        let dx =
            simd_dot(row.turn.0, turn) + simd_dot(row.shift.0, shift) + (row.lens.0 * lensChange).sum() + simd_dot(row.center.0, center)
        let dy =
            simd_dot(row.turn.1, turn) + simd_dot(row.shift.1, shift) + (row.lens.1 * lensChange).sum() + simd_dot(row.center.1, center)
        return row.point.0 * dx + row.point.1 * dy
    }
}
