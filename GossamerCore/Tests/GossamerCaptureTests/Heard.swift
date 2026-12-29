import Foundation
import Synchronization
import Testing

@testable import GossamerCapture

final class Heard: Sendable
{
    let takes = Mutex<[Rig.LocalTake?]>([])
    func listen(to rig: Rig)
    {
        rig.takeChanged = { take in self.takes.withLock { $0.append(take) } }
    }
    var last: Rig.LocalTake? { takes.withLock { $0.last ?? nil } }
}
