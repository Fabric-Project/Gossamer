import Foundation
import Synchronization
import Testing
@testable import GossamerCapture

/// Phones in one room: messages take a while, and the unreliable ones get lost now and then.
private final class Room: Sendable {
    final class Link: RigLink, @unchecked Sendable {
        let name: String, room: Room, clock: @Sendable () -> Int64
        var received: (@Sendable (Data, String, Int64) -> Void)?
        var changed: (@Sendable ([String]) -> Void)?
        init(_ name: String, _ room: Room, _ clock: @escaping @Sendable () -> Int64) { (self.name, self.room, self.clock) = (name, room, clock) }

        func send(_ data: Data, to: String?, reliable: Bool) {
            for other in room.links.withLock({ $0 }) where other.name != name && (to == nil || other.name == to) {
                if !reliable, Int.random(in: 0..<5) == 0 { continue }
                room.queue.asyncAfter(deadline: .now() + .microseconds(Int.random(in: 1000...12000))) { [name] in other.received?(data, name, other.clock()) }
            }
        }
    }
    let links = Mutex<[Link]>([]), queue = DispatchQueue(label: "room")

    func join(_ name: String, _ clock: @escaping @Sendable () -> Int64) -> Link {
        let link = Link(name, self, clock)
        links.withLock { $0.append(link) }
        return link
    }
    func connect() { set(links.withLock { $0 }) }
    func set(_ present: [Link]) {
        links.withLock { $0 = present }
        for link in present { link.changed?(present.map(\.name).filter { $0 != link.name }) }
    }
}

private final class Heard: Sendable {
    let takes = Mutex<[Rig.LocalTake?]>([])
    func listen(to rig: Rig) { rig.takeChanged = { take in self.takes.withLock { $0.append(take) } } }
    var last: Rig.LocalTake? { takes.withLock { $0.last ?? nil } }
}

@Suite(.serialized) struct RigTests {
    private func wait(_ seconds: Double = 4, for condition: () -> Bool) async throws {
        let end = Date().addingTimeInterval(seconds)
        while !condition() { try #require(Date() < end, "took too long"); try await Task.sleep(for: .milliseconds(5)) }
    }

    @Test func allStartAndStopAtTheSameMoment() async throws {
        let room = Room(), offsets: [Int64] = [0, 7_000_000_000_000, -3_000_000_123]
        let links = offsets.enumerated().map { i, offset in room.join("phone \(i)") { hostNanoseconds() + offset } }
        let rigs = links.enumerated().map { i, link in Rig(role: i == 0 ? .main : .follower, link: link, status: RigStatus(name: link.name), now: link.clock) }
        let heard = rigs.map { rig in let h = Heard(); h.listen(to: rig); return h }
        rigs.forEach { $0.start() }
        room.connect()
        try await wait { zip(rigs, links).allSatisfy { ($0.shared(at: $1.clock())?.error ?? .max) < 4_000_000 } }

        rigs[0].record()
        try await wait { heard.allSatisfy { $0.last != nil } }
        // By a clock on the wall, which the phones don't have
        let starts = zip(heard, offsets).map { $0.last!.start - $1 }
        #expect(starts.allSatisfy { abs($0 - starts[0]) < 5_000_000 }, "\(starts)")
        #expect(starts[0] > hostNanoseconds(), "heard of it too late")
        #expect(heard.allSatisfy { $0.last!.error < 6_000_000 })

        rigs[0].endTake()
        try await wait { heard.allSatisfy { $0.last?.stop != nil } }
        let stops = zip(heard, offsets).map { $0.last!.stop! - $1 }
        #expect(stops.allSatisfy { abs($0 - stops[0]) < 5_000_000 }, "\(stops)")
        #expect(Set(heard.map { $0.last!.take.id }).count == 1)
        // The end doesn't move the start.
        #expect(zip(heard, offsets).map { $0.last!.start - $1 } == starts)
        try await wait(6) { heard.allSatisfy { $0.last == nil } }
        rigs.forEach { $0.stop() }
    }

    /// However a take ended, the next one can start as soon as the phone says so.
    @Test func anotherTakeCanFollow() async throws {
        let rig = Rig(role: .main, link: NoLink(), status: RigStatus(name: "alone"))
        let heard = Heard(), hasTake = Mutex(false)
        heard.listen(to: rig)
        rig.stateChanged = { state in hasTake.withLock { $0 = state.hasTake } }
        rig.start()

        rig.record()
        try await wait { heard.last != nil && hasTake.withLock { $0 } }
        let first = try #require(heard.last).take.id
        rig.record()
        rig.endTake()
        rig.endTake()
        try await wait(2) { !hasTake.withLock { $0 } }
        #expect(heard.last == nil)

        rig.record()
        try await wait { heard.last != nil }
        #expect(heard.last?.take.id != first)
        rig.stop()
    }

    /// One that comes later learns what is going on, and one that was away hears that it is over.
    @Test func latecomersCatchUp() async throws {
        let room = Room(), main = room.join("main", hostNanoseconds), late = room.join("late") { hostNanoseconds() + 5_000_000_000 }
        let rigs = [Rig(role: .main, link: main, status: RigStatus(name: "main")), Rig(role: .follower, link: late, status: RigStatus(name: "late"), now: late.clock)]
        let heard = Heard()
        heard.listen(to: rigs[1])
        rigs.forEach { $0.start() }
        room.set([main])
        rigs[0].record()
        try await Task.sleep(for: .milliseconds(300))
        #expect(heard.last == nil)
        room.set([main, late])
        try await wait { heard.last != nil }
        #expect(heard.last?.stop == nil)

        room.set([main])
        late.changed?([])
        rigs[0].endTake()
        try await Task.sleep(for: .milliseconds(3300))
        #expect(heard.last != nil, "goes on alone")
        room.set([main, late])
        try await wait { heard.last == nil }
        rigs.forEach { $0.stop() }
    }

    @Test func settingsAndStatusReachTheOthers() async throws {
        let room = Room(), main = room.join("main", hostNanoseconds), other = room.join("other", hostNanoseconds)
        let rigs = [Rig(role: .main, link: main, status: RigStatus(name: "Anna")), Rig(role: .follower, link: other, status: RigStatus(name: "Ben"))]
        let settings = Mutex<RigSettings?>(nil), state = Mutex<Rig.State?>(nil)
        rigs[1].settingsChanged = { new in settings.withLock { $0 = new } }
        rigs[0].stateChanged = { new in state.withLock { $0 = new } }
        rigs.forEach { $0.start() }
        room.connect()
        var wanted = RigSettings()
        (wanted.frameRate, wanted.second) = (60, .ultraWide)
        rigs[0].change(wanted)
        try await wait { settings.withLock { $0 } == wanted }
        try await wait { state.withLock { $0?.phones["other"]?.name == "Ben" && $0?.phones["other"]?.clockError != nil } }
        rigs.forEach { $0.stop() }
    }
}
