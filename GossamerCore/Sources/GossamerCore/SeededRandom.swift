import Dispatch
import Foundation
import Metal
import simd

/// SplitMix64, so that a seed always gives the same run.
struct SeededRandom: RandomNumberGenerator
{
    var state: UInt64
    mutating func next() -> UInt64
    {
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ z >> 30) &* 0xbf58476d1ce4e5b9
        z = (z ^ z >> 27) &* 0x94d049bb133111eb
        return z ^ z >> 31
    }
}
