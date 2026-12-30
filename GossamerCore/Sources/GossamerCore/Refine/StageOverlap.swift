import Foundation
import Metal

/// Whether there is memory for two stages of finding cameras at the same time: the network and photo details, or matching and solving
enum StageOverlap
{
    private static let leastMemory: UInt64 = 16_000_000_000

    /// Never on phones, where an app gets about 3 GB
    static func hasRoom(on device: MTLDevice) -> Bool
    {
        #if os(macOS)
            return ProcessInfo.processInfo.physicalMemory >= leastMemory
                && device.currentAllocatedSize < Int(device.recommendedMaxWorkingSetSize / 2)
        #else
            return false
        #endif
    }
}
