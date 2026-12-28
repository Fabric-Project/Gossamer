import AVFoundation
import CoreGraphics
import Foundation
import ImageIO

extension Projection
{
    struct Box
    {
        var name: String
        var start, size, header: Int
        /// Nil if there is no whole box at `at`. `limit` counts from `at`.
        init?(_ b: [UInt8], _ at: Int, limit: UInt64)
        {
            guard at + 8 <= b.count else
            {
                return nil
            }
            func number(_ from: Int, _ count: Int) -> UInt64
            {
                (0..<count).reduce(0) { $0 << 8 | UInt64(b[from + $1]) }
            }
            var size = number(at, 4)
            var header = 8
            if size == 1
            {
                guard at + 16 <= b.count else
                {
                    return nil
                }
                size = number(at + 8, 8)
                header = 16
            }
            else if size == 0
            {
                size = limit
            }
            guard size >= UInt64(header), size <= limit else
            {
                return nil
            }
            name = String(decoding: b[at + 4..<at + 8], as: UTF8.self)
            start = at
            self.size = Int(size)
            self.header = header
        }
        var inside: Range<Int> { start + header..<start + size }
    }
}
