import Accelerate
import Foundation
import Metal

extension SafeTensors
{
    struct Entry
    {
        var type: String
        var shape: [Int]
        var range: Range<Int>
    }
}
