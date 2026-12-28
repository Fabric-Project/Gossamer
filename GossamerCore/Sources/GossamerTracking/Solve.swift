import Accelerate
import Foundation
import simd

/// Solves a x = b for a symmetric positive definite n x n matrix, of which it reads the lower half, leaving x in `b`. False if it is not positive definite.
public func solveSymmetric(_ a: inout [Double], _ b: inout [Double], _ n: Int) -> Bool {
    let block = 64
    var panel: [Double] = [], product: [Double] = []
    let factored = a.withUnsafeMutableBufferPointer { a -> Bool in
        for start in stride(from: 0, to: n, by: block) {
            let end = min(start + block, n), size = end - start, rest = n - end
            for j in start..<end {
                var d = a[j * n + j]
                for k in start..<j { d -= a[j * n + k] * a[j * n + k] }
                guard d > 0, d.isFinite else { return false }
                let root = d.squareRoot()
                a[j * n + j] = root
                for i in j + 1..<max(end, j + 1) {
                    var v = a[i * n + j]
                    for k in start..<j { v -= a[i * n + k] * a[j * n + k] }
                    a[i * n + j] = v / root
                }
            }
            guard rest > 0 else { continue }
            // Below the block: L21 = A21 L11^-T, then A22 -= L21 L21^T.
            nonisolated(unsafe) let all = a.baseAddress!
            let bands = max(1, min(rest / 32, 16))
            DispatchQueue.concurrentPerform(iterations: bands) { band in
                for i in end + rest * band / bands..<end + rest * (band + 1) / bands {
                    for j in start..<end {
                        var v = all[i * n + j]
                        for k in start..<j { v -= all[i * n + k] * all[j * n + k] }
                        all[i * n + j] = v / all[j * n + j]
                    }
                }
            }
            panel = []
            panel.reserveCapacity(rest * size)
            for i in end..<n { panel += a[i * n + start..<i * n + end] }
            var turned = [Double](repeating: 0, count: rest * size)
            vDSP_mtransD(panel, 1, &turned, 1, vDSP_Length(size), vDSP_Length(rest))
            if product.count < rest * rest { product = [Double](repeating: 0, count: rest * rest) }
            vDSP_mmulD(panel, 1, turned, 1, &product, 1, vDSP_Length(rest), vDSP_Length(rest), vDSP_Length(size))
            product.withUnsafeBufferPointer { p in
                for i in 0..<rest {
                    let row = a.baseAddress! + (end + i) * n + end
                    vDSP_vsubD(p.baseAddress! + i * rest, 1, row, 1, row, 1, vDSP_Length(i + 1))
                }
            }
        }
        return true
    }
    guard factored else { return false }
    for i in 0..<n {
        for k in 0..<i { b[i] -= a[i * n + k] * b[k] }
        b[i] /= a[i * n + i]
    }
    for i in (0..<n).reversed() {
        b[i] /= a[i * n + i]
        for k in 0..<i { b[k] -= a[i * n + k] * b[i] }
    }
    return true
}

/// Rotation by the vector's length around its direction.
public func turn(_ v: SIMD3<Double>) -> simd_double3x3 {
    let angle = simd_length(v)
    return angle > 1e-300 ? simd_double3x3(simd_quatd(angle: angle, axis: v / angle)) : matrix_identity_double3x3
}
