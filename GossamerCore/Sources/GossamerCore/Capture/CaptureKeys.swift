import CoreMedia
import Foundation
import simd

/// Names of what Gossamer Capture adds to its movies.
public enum CaptureKeys
{
    public static let info = "mdta/graphics.fabric.gossamer.capture"
    public static let motion = "mdta/graphics.fabric.gossamer.motion"
    public static let pose = "mdta/graphics.fabric.gossamer.pose"
    public static let lens = "mdta/graphics.fabric.gossamer.lens"
    public static let clock = "mdta/graphics.fabric.gossamer.clock"
    /// Timecode counts these per second: a multiple of all usual frame rates, and fine enough to line up movies.
    public static let timecodeRate: Int32 = 240
}
