import Dispatch
import Foundation

/// Sorts indices by their codes on all cores, 11 bits at a time. Equal codes stay in order.
///
/// Each core counts the digits in its own block. Sums over these counts tell every block where its indices go.
struct RadixOrder
{
    private static let digitBits: UInt64 = 11
    private static let digitCount = 1 << Int(digitBits)
    /// Smaller blocks are not worth another core.
    private static let smallestBlock = 4096

    private let codes: [UInt64]
    private let blockCount: Int

    init(codes: [UInt64])
    {
        self.codes = codes
        blockCount = max(min(ProcessInfo.processInfo.activeProcessorCount, codes.count / Self.smallestBlock), 1)
    }

    func sorted() -> [Int]
    {
        var order = Array(codes.indices)
        var sortedOrder = order
        let largest = codes.max() ?? 0
        let usedBits = UInt64(largest.bitWidth - largest.leadingZeroBitCount)
        for shift in stride(from: 0, to: usedBits, by: Int(Self.digitBits))
        {
            let counts = countDigits(of: order, shift: shift)
            move(order, to: &sortedOrder, starts: Self.starts(from: counts), shift: shift)
            swap(&order, &sortedOrder)
        }
        return order
    }

    private func range(ofBlock block: Int) -> Range<Int>
    {
        codes.count * block / blockCount..<codes.count * (block + 1) / blockCount
    }

    private func digit(_ index: Int, shift: UInt64) -> Int
    {
        Int(codes[index] >> shift) & (Self.digitCount - 1)
    }

    /// Per block, how often each digit is in it
    private func countDigits(of order: [Int], shift: UInt64) -> [[Int]]
    {
        concurrentValues(blockCount) { block in
            var counts = [Int](repeating: 0, count: Self.digitCount)
            for place in range(ofBlock: block)
            {
                counts[digit(order[place], shift: shift)] += 1
            }
            return counts
        }
    }

    /// Per block and digit, where the first index goes
    private static func starts(from counts: [[Int]]) -> [[Int]]
    {
        var starts = counts
        var sum = 0
        for digit in 0..<digitCount
        {
            for block in counts.indices
            {
                starts[block][digit] = sum
                sum += counts[block][digit]
            }
        }
        return starts
    }

    private func move(_ order: [Int], to target: inout [Int], starts: [[Int]], shift: UInt64)
    {
        target.withUnsafeMutableBufferPointer { buffer in
            nonisolated(unsafe) let output = buffer
            DispatchQueue.concurrentPerform(iterations: blockCount) { block in
                var next = starts[block]
                for place in range(ofBlock: block)
                {
                    let digit = digit(order[place], shift: shift)
                    output[next[digit]] = order[place]
                    next[digit] += 1
                }
            }
        }
    }
}
