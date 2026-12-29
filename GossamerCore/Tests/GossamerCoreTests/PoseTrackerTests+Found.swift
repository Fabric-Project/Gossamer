import CoreGraphics
import CoreVideo
import Foundation
import GossamerTracking
import Metal
import Testing
import VideoToolbox
import simd

@testable import GossamerCore

extension PoseTrackerTests
{
    final class Found: @unchecked Sendable
    {
        private let lock = NSLock()
        private var samples: [PoseSample] = []
        var all: [PoseSample] { lock.withLock { samples } }
        func add(_ sample: PoseSample)
        {
            lock.withLock { samples.append(sample) }
        }
    }
}
