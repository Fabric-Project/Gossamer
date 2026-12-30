import GossamerLAPACK

/// Solves a x = b for a symmetric positive definite n x n matrix, of which it reads the lower half, leaving x in `b`. False if it is not positive definite.
public func solveSymmetric(_ a: inout [Double], _ b: inout [Double], _ n: Int) -> Bool
{
    n == 0 || gossamerSolveSymmetric(&a, &b, Int32(n)) && b.allSatisfy(\.isFinite)
}

/// The same for numbers that are not in arrays: n * n in `a`, and n in `b`
public func solveSymmetric(_ a: UnsafeMutablePointer<Double>, _ b: UnsafeMutablePointer<Double>, _ n: Int) -> Bool
{
    n == 0 || gossamerSolveSymmetric(a, b, Int32(n)) && (0..<n).allSatisfy { b[$0].isFinite }
}
