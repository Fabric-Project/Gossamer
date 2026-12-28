import Foundation
import simd

/// Turns spherical harmonics along with the splats that have them, so that shine stays where it was.
struct HarmonicTurn
{
    static let count = 15
    /// The new value of each harmonic from the old ones. Row after row; those of different degrees never mix.
    private let matrix: [Float]

    init(_ turn: simd_quatd)
    {
        let directions = Self.directions
        let turned = directions.map { Self.basis($0) }
        let original = directions.map { Self.basis(turn.inverse.act($0)) }
        var matrix = [Float](repeating: 0, count: Self.count * Self.count)
        for degree in [0..<3, 3..<8, 8..<15]
        {
            for old in degree
            {
                var equations = NormalEquations(degree.count)
                for (new, before) in zip(turned, original)
                {
                    equations.add(Array(new[degree]), -before[old], weight: 1)
                }
                for (row, value) in zip(degree, equations.solved()!)
                {
                    matrix[row * Self.count + old] = Float(value)
                }
            }
        }
        self.matrix = matrix
    }

    /// `values` holds three colors for each harmonic.
    func apply(to values: UnsafeMutablePointer<Float>)
    {
        let old = (0..<Self.count).map { SIMD3(values[$0 * 3], values[$0 * 3 + 1], values[$0 * 3 + 2]) }
        for row in 0..<Self.count
        {
            var sum = SIMD3<Float>.zero
            for column in 0..<Self.count
            {
                sum += matrix[row * Self.count + column] * old[column]
            }
            for color in 0..<3
            {
                values[row * 3 + color] = sum[color]
            }
        }
    }

    /// Spread evenly over a ball
    private static var directions: [SIMD3<Double>]
    {
        (0..<200).map { index in
            let z = 1 - (2 * Double(index) + 1) / 200
            let angle = Double(index) * .pi * (3 - 5.0.squareRoot())
            let radius = (1 - z * z).squareRoot()
            return SIMD3(radius * cos(angle), radius * sin(angle), z)
        }
    }

    /// The same as `shBasis` in Common.metal
    static func basis(_ d: SIMD3<Double>) -> [Double]
    {
        let (x, y, z) = (d.x, d.y, d.z)
        let (xx, yy, zz) = (x * x, y * y, z * z)
        let first = [-0.4886025119 * y, 0.4886025119 * z, -0.4886025119 * x]
        let second = [
            1.0925484306 * x * y, -1.0925484306 * y * z, 0.3153915653 * (2 * zz - xx - yy), -1.0925484306 * x * z,
            0.5462742153 * (xx - yy)
        ]
        let third = [
            -0.5900435899 * y * (3 * xx - yy), 2.8906114426 * x * y * z, -0.4570457995 * y * (4 * zz - xx - yy),
            0.3731763326 * z * (2 * zz - 3 * xx - 3 * yy), -0.4570457995 * x * (4 * zz - xx - yy), 1.4453057213 * z * (xx - yy),
            -0.5900435899 * x * (xx - 3 * yy)
        ]
        return first + second + third
    }
}
