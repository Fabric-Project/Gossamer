import Foundation
import simd

/// Finds the pose that puts corners where they are in a frame.
struct PoseSolver {
    private static let noise = PoseTracker.noise * PoseTracker.noise

    private let frame: PoseTracker.Frame, corners: [PoseTracker.Corner], predicted: PoseTracker.Pose, seconds: Float
    private var pose: PoseTracker.Pose
    private var matrix = [Double](repeating: 0, count: 36), right = [Double](repeating: 0, count: 6)

    /// `seconds` have passed since the last frame.
    init(frame: PoseTracker.Frame, corners: [PoseTracker.Corner], predicted: PoseTracker.Pose, seconds: Float) {
        self.frame = frame
        self.corners = corners
        self.predicted = predicted
        self.seconds = seconds
        pose = predicted
    }

    /// Also tells which corners agree.
    mutating func solve() -> (pose: PoseTracker.Pose, agree: [Bool]) {
        for round in 0..<10 {
            clear()
            let limit: Float = round < 3 ? 64 : round < 6 ? 25 : 9
            for corner in corners {
                add(corner, limit)
            }
            holdOn()
            guard solveSymmetric(&matrix, &right, 6) else {
                break
            }
            let shift = move()
            if round > 6, simd_length(shift) < 1e-5 {
                break
            }
        }
        pose.turn = simd_float3x3(simd_quatf(pose.turn).normalized)
        return (pose, corners.map { error($0) < 9 })
    }

    private mutating func clear() {
        for k in matrix.indices {
            matrix[k] = 0
        }
        for k in right.indices {
            right[k] = 0
        }
    }

    /// How far off a corner is, and by how much that changes with its nearness
    private func off(_ corner: PoseTracker.Corner) -> (error: SIMD2<Float>, slope: SIMD2<Float>, p: SIMD3<Float>)? {
        let p = pose.turn * (corner.place - pose.place)
        guard p.z > 0.05 else {
            return nil
        }
        let d = pose.turn * corner.ray * (-1 / (corner.nearness * corner.nearness))
        let u = SIMD2(p.x, p.y) / p.z
        return (u * frame.focal + frame.center - corner.at, frame.focal * (SIMD2(d.x, d.y) - u * d.z) / p.z, p)
    }

    /// Squared, compared with what is usual
    private func error(_ corner: PoseTracker.Corner) -> Float {
        guard let (e, v, _) = off(corner) else {
            return .infinity
        }
        let along = simd_dot(e, v)
        return (simd_length_squared(e) - corner.doubt * along * along / (Self.noise + corner.doubt * simd_length_squared(v))) / Self.noise
    }

    private mutating func add(_ corner: PoseTracker.Corner, _ limit: Float) {
        guard let (e, v, p) = off(corner) else {
            return
        }
        let noise = Self.noise
        let k = corner.doubt / (noise + corner.doubt * simd_length_squared(v))
        let along = simd_dot(e, v)
        let squared = (simd_length_squared(e) - k * along * along) / noise
        let weight = 1 / (noise * (1 + squared / limit) * (1 + squared / limit))
        let slopes = slopes(p)
        let pull = weight * (e - k * along * v)
        for a in 0..<6 {
            let own = slopes[a]
            let weighted = weight * (own - k * simd_dot(own, v) * v)
            right[a] -= Double(own.x * pull.x + own.y * pull.y)
            for b in 0..<6 {
                matrix[a * 6 + b] += Double(weighted.x * slopes[b].x + weighted.y * slopes[b].y)
            }
        }
    }

    /// How a pixel moves when the camera turns and shifts
    @inline(__always) private func slopes(_ p: SIMD3<Float>) -> [SIMD2<Float>] {
        let dx = SIMD3(frame.focal.x, 0, -frame.focal.x * p.x / p.z) / p.z
        let dy = SIMD3(0, frame.focal.y, -frame.focal.y * p.y / p.z) / p.z
        let (cx, cy) = (simd_cross(p, dx), simd_cross(p, dy))
        return [[cx.x, cy.x], [cx.y, cy.y], [cx.z, cy.z], [dx.x, dy.x], [dx.y, dy.y], [dx.z, dy.z]]
    }

    /// The gyroscope is sure to a tenth of a degree. How fast the phone moves can change by some 10 m/s². Over half a minute, the gyroscope drifts by a degree,
    /// and corners by up to 28, so it also holds the direction.
    private mutating func holdOn() {
        let angle = Self.angle(pose.turn * predicted.turn.transpose)
        let sure = Double(1 / pow(0.0008 + 0.02 * seconds, 2))
        let slow = Double(1 / pow(0.002 + 10 * seconds * seconds, 2))
        let moved = pose.turn * (predicted.place - pose.place)
        let drift = Self.angle(pose.turn * frame.turn.transpose)
        let steady = 1 / (0.0015 * 0.0015)
        for a in 0..<3 {
            matrix[a * 7] += sure + steady
            right[a] -= sure * Double(angle[a]) + steady * Double(drift[a])
            matrix[(a + 3) * 7] += slow
            right[a + 3] -= slow * Double(moved[a])
        }
    }

    private static func angle(_ turn: simd_float3x3) -> SIMD3<Float> {
        let turned = simd_quatf(turn)
        return (turned.real < 0 ? -2 : 2) * turned.imag
    }

    /// The camera's directions turn and shift: p' = turn * p + shift. Returns the shift.
    private mutating func move() -> SIMD3<Float> {
        let columns = turn(SIMD3(right[0], right[1], right[2])).columns
        let turned = simd_float3x3(SIMD3<Float>(columns.0), SIMD3<Float>(columns.1), SIMD3<Float>(columns.2))
        let shift = SIMD3<Float>(SIMD3(right[3], right[4], right[5]))
        pose.turn = turned * pose.turn
        pose.place -= pose.turn.transpose * shift
        return shift
    }
}
