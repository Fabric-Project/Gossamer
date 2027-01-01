import Foundation
import Synchronization
import Testing

@testable import GossamerCapture

extension Room
{
    final class Link: RigLink, @unchecked Sendable
    {
        var localID: String { name }
        let name: String, room: Room, clock: @Sendable () -> Int64
        var received: (@Sendable (Data, String, Int64) -> Void)?
        var changed: (@Sendable ([String]) -> Void)?
        /// As `NetworkRigLink` does for followers, if set
        var onlyHears: String?
        init(_ name: String, _ room: Room, _ clock: @escaping @Sendable () -> Int64)
        {
            self.name = name
            self.room = room
            self.clock = clock
        }

        func send(_ data: Data, to: String?, reliable: Bool)
        {
            for other in room.links.withLock({ $0 }) where other.name != name && (to == nil || other.name == to)
                && (other.onlyHears ?? name) == name
            {
                if !reliable, Int.random(in: 0..<5) == 0
                {
                    continue
                }
                room.queue.asyncAfter(deadline: .now() + .microseconds(Int.random(in: 1000...12000))) { [name] in
                    other.received?(data, name, other.clock())
                }
            }
        }
    }
}
