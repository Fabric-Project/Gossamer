import Foundation
import Metal

struct LearningRates
{
    var position, scale, rotation, opacity, dc, rest: Float
    var velocity: Float = 0, time: Float = 0, duration: Float = 0
}
