import Foundation
import Synchronization
import Testing

@testable import GossamerCapture

/// Phones in one room: messages take a while, and the unreliable ones get lost now and then.
final class Room: Sendable
{
    let links = Mutex<[Link]>([]), queue = DispatchQueue(label: "room")

    func join(_ name: String, _ clock: @escaping @Sendable () -> Int64) -> Link
    {
        let link = Link(name, self, clock)
        links.withLock { $0.append(link) }
        return link
    }
    func connect()
    {
        set(links.withLock { $0 })
    }
    func set(_ present: [Link])
    {
        links.withLock { $0 = present }
        for link in present
        {
            link.changed?(present.map(\.name).filter { $0 != link.name })
        }
    }
}
