import Accelerate
import Dispatch

/// Solves a x = b for a symmetric positive definite n x n matrix, of which it reads the lower half, leaving x in `b`. False if it is not positive definite.
public func solveSymmetric(_ a: inout [Double], _ b: inout [Double], _ n: Int) -> Bool
{
    let isFactored = a.withUnsafeMutableBufferPointer { matrix -> Bool in
        var factorization = CholeskyFactorization(matrix.baseAddress!, n)
        return factorization.run()
    }
    guard isFactored else
    {
        return false
    }
    substitute(a, &b, n)
    return true
}

/// Solves with the factored matrix, forwards and then backwards.
private func substitute(_ a: [Double], _ b: inout [Double], _ n: Int)
{
    for i in 0..<n
    {
        for k in 0..<i
        {
            b[i] -= a[i * n + k] * b[k]
        }
        b[i] /= a[i * n + i]
    }
    for i in (0..<n).reversed()
    {
        b[i] /= a[i * n + i]
        for k in 0..<i
        {
            b[k] -= a[i * n + k] * b[i]
        }
    }
}
