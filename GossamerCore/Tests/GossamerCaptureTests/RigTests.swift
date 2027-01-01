import Foundation
import Synchronization
import Testing

@testable import GossamerCapture

@Suite(.serialized) struct RigTests
{
    private func wait(_ seconds: Double = 4, for condition: () -> Bool) async throws
    {
        let end = Date().addingTimeInterval(seconds)
        while !condition()
        {
            try #require(Date() < end, "took too long")
            try await Task.sleep(for: .milliseconds(5))
        }
    }

    @Test func allStartAndStopAtTheSameMoment() async throws
    {
        let room = Room()
        let offsets: [Int64] = [0, 7_000_000_000_000, -3_000_000_123]
        let links = offsets.enumerated().map { i, offset in room.join("phone \(i)") { hostNanoseconds() + offset } }
        let rigs = links.enumerated().map { i, link in
            Rig(role: i == 0 ? .main : .follower, link: link, status: RigStatus(name: link.name), now: link.clock)
        }
        let heard = rigs.map { rig in
            let h = Heard()
            h.listen(to: rig)
            return h
        }
        rigs.forEach { $0.start() }
        room.connect()
        try await wait { zip(rigs, links).allSatisfy { ($0.shared(at: $1.clock())?.error ?? .max) < 4_000_000 } }

        let label = Take.Label(session: "test scene", number: 3)
        rigs[0].record(as: label)
        try await wait { heard.allSatisfy { $0.last != nil } }
        #expect(heard.allSatisfy { $0.last!.take.label == label })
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
    @Test func anotherTakeCanFollow() async throws
    {
        let rig = Rig(role: .main, link: NoLink(), status: RigStatus(name: "alone"))
        let heard = Heard()
        let hasTake = Mutex(false)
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

    /// If the main phone can't write its movie, it ends the take, before the first frame if need be. The others must stop too, and all be ready for the next.
    @Test func allRecoverWhenTheMainPhoneFailsBeforeTheStart() async throws
    {
        let room = Room()
        let offsets: [Int64] = [0, 7_000_000_000_000, -3_000_000_123]
        let links = offsets.enumerated().map { i, offset in room.join("phone \(i)") { hostNanoseconds() + offset } }
        let rigs = links.enumerated().map { i, link in
            Rig(role: i == 0 ? .main : .follower, link: link, status: RigStatus(name: link.name), now: link.clock)
        }
        let heard = rigs.map { rig in
            let heard = Heard()
            heard.listen(to: rig)
            return heard
        }
        let isBusy = Mutex(false)
        rigs[0].stateChanged = { state in isBusy.withLock { $0 = state.hasTake } }
        rigs.forEach { $0.start() }
        room.connect()
        try await wait { zip(rigs, links).allSatisfy { ($0.shared(at: $1.clock())?.error ?? .max) < 4_000_000 } }

        rigs[0].record()
        try await wait { heard.allSatisfy { $0.last != nil } }
        let failed = try #require(heard[0].last)
        #expect(failed.start > hostNanoseconds(), "still counting down")
        rigs[0].endTake()

        try await wait { heard.allSatisfy { $0.last?.stop != nil } }
        #expect(heard.allSatisfy { $0.last!.stop! >= $0.last!.start }, "no movie ends before it starts")
        try await wait(6) { heard.allSatisfy { $0.last == nil } && !isBusy.withLock { $0 } }

        rigs[0].record()
        try await wait { heard.allSatisfy { $0.last != nil } }
        #expect(heard.allSatisfy { $0.last!.take.id != failed.take.id && $0.last!.stop == nil })
        rigs.forEach { $0.stop() }
    }

    /// One that comes later learns what is going on, and one that was away hears that it is over.
    @Test func latecomersCatchUp() async throws
    {
        let room = Room()
        let main = room.join("main", hostNanoseconds)
        let late = room.join("late") { hostNanoseconds() + 5_000_000_000 }
        let rigs = [
            Rig(role: .main, link: main, status: RigStatus(name: "main")),
            Rig(role: .follower, link: late, status: RigStatus(name: "late"), now: late.clock)
        ]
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

    @Test func settingsAndStatusReachTheOthers() async throws
    {
        let room = Room()
        let main = room.join("main", hostNanoseconds)
        let other = room.join("other", hostNanoseconds)
        let rigs = [
            Rig(role: .main, link: main, status: RigStatus(name: "Anna")),
            Rig(role: .follower, link: other, status: RigStatus(name: "Ben"))
        ]
        let settings = Mutex<RigSettings?>(nil)
        let state = Mutex<Rig.State?>(nil)
        rigs[1].settingsChanged = { new in settings.withLock { $0 = new } }
        rigs[0].stateChanged = { new in state.withLock { $0 = new } }
        rigs.forEach { $0.start() }
        room.connect()
        var wanted = RigSettings()
        wanted.frameRate = 60
        wanted.second = .ultraWide
        rigs[0].change(wanted)
        try await wait { settings.withLock { $0 } == wanted }
        try await wait { state.withLock { $0?.phones["other"]?.name == "Ben" && $0?.phones["other"]?.clockError != nil } }
        rigs.forEach { $0.stop() }
    }
}

extension RigTests
{
    @Test func onlyLeadCanRequestShoot() async throws
    {
        let room = Room()
        let main = Rig(role: .main, link: room.join("main", hostNanoseconds), status: RigStatus(name: "main"))
        let shoot = UUID()
        var allowed = RigStatus(name: "other")
        allowed.sharesShoot = shoot
        let other = Rig(role: .follower, link: room.join("other", hostNanoseconds), status: allowed)
        let silent = Rig(role: .follower, link: room.join("silent", hostNanoseconds), status: RigStatus(name: "silent"))
        let ready = Mutex(false)
        main.stateChanged = { state in
            ready.withLock { $0 = state.phones["other"]?.sharesShoot == shoot && state.phones["silent"] != nil }
        }
        let heard = Mutex<[ShootCommand]>([])
        other.shootCommand = { command in heard.withLock { $0.append(command) } }
        silent.shootCommand = { _ in Issue.record("Sent a pairing key to a phone that did not opt in") }
        main.shootCommand = { command in heard.withLock { $0.append(command) } }
        main.start()
        other.start()
        silent.start()
        defer { main.stop(); other.stop(); silent.stop() }
        room.connect()
        try await wait { ready.withLock { $0 } && other.shared(at: hostNanoseconds()) != nil }
        // A follower can revoke and grant sharing between periodic status reports.
        other.update(RigStatus(name: "other"))
        try await wait(0.4) { !ready.withLock { $0 } }
        other.update(allowed)
        try await wait(0.4) { ready.withLock { $0 } }
        let command = ShootCommand.send(shoot: shoot, receiver: "Mac", code: "pairing", sessionName: "Timecode Test")
        other.broadcast(.cancel)
        main.broadcast(command)
        try await wait { heard.withLock { !$0.isEmpty } }
        #expect(heard.withLock { $0 } == [command])
    }
}

extension RigTests
{
    /// The main phone says what to focus on, and hears once each phone has done so.
    @Test func allAimAsTheMainPhoneWants() async throws
    {
        let room = Room()
        let main = room.join("main", hostNanoseconds), other = room.join("other", hostNanoseconds), late = room.join("late", hostNanoseconds)
        var status = RigStatus(name: "other")
        status.isAiming = false
        let rigs = [
            Rig(role: .main, link: main, status: RigStatus(name: "main")), Rig(role: .follower, link: other, status: status),
            Rig(role: .follower, link: late, status: RigStatus(name: "late"))
        ]
        let heard = Mutex<[Aim?]>([]), heardLate = Mutex<[Aim?]>([]), phone = Mutex<RigStatus?>(nil)
        rigs[1].aimChanged = { new in heard.withLock { $0.append(new) } }
        rigs[2].aimChanged = { new in heardLate.withLock { $0.append(new) } }
        rigs[0].stateChanged = { state in phone.withLock { $0 = state.phones["other"] } }
        rigs.forEach { $0.start() }
        defer { rigs.forEach { $0.stop() } }
        room.set([main, other])
        try await wait { heard.withLock { $0 } == [nil] }
        try await wait { phone.withLock { $0 }?.isAiming == false }

        let wish = Aim(bias: -0.5)
        rigs[1].aim(Aim()) // Only the main phone decides.
        rigs[0].aim(wish)
        try await wait(0.5) { heard.withLock { $0 } == [nil, wish] }
        #expect(phone.withLock { $0 }?.isSettling(for: wish) == true)

        (status.aim, status.isAiming) = (wish, true)
        rigs[1].update(status)
        try await wait(0.5) { phone.withLock { $0 }?.isAiming == true }
        #expect(phone.withLock { $0 }?.isSettling(for: wish) == true)
        status.isAiming = false
        rigs[1].update(status)
        try await wait(0.5) { phone.withLock { $0 }?.isSettling(for: wish) == false }

        room.set([main, other, late])
        try await wait { heardLate.withLock { $0 } == [wish] }
        rigs[0].aim(nil)
        try await wait { heard.withLock { $0 } == [nil, wish, nil] && heardLate.withLock { $0 } == [wish, nil] }
    }

    @Test func aPhoneIsReadyOnceItHasSettled()
    {
        let wish = Aim()
        var status = RigStatus(name: "phone")
        (status.activity, status.clockError, status.aim, status.isAiming) = (.ready, 0, wish, false)
        #expect(status.isReady(for: wish))
        #expect(!status.isReady(for: Aim(id: wish.id, bias: 1)), "has yet to change its exposure")
        #expect(!status.isReady(for: nil), "still holds on to it")
        status.isAiming = true
        #expect(!status.isReady(for: wish))
        (status.aim, status.isAiming) = (nil, nil)
        #expect(status.isReady(for: wish), "an older app can't tell, so nobody waits for it")
    }

    /// Phones may have different versions of the app.
    @Test func plansOfOlderAppsHaveNoAim() throws
    {
        let new = try JSONEncoder().encode(RigMessage.plan(nil, RigSettings(), nil))
        #expect(!String(decoding: new, as: UTF8.self).contains("_2"), "looks as it did before")
        #expect(try JSONDecoder().decode(RigMessage.self, from: new) == .plan(nil, RigSettings(), nil))
    }
}

extension RigTests
{
    /// Followers only listen to the main phone, so that is how they hear of each other.
    @Test func followersHearOfEachOther() async throws
    {
        let room = Room()
        let links = ["main", "a", "b"].map { room.join($0, hostNanoseconds) }
        links[1].onlyHears = "main"
        links[2].onlyHears = "main"
        var status = RigStatus(name: "Anna")
        status.activity = .ready
        status.isAiming = false
        let rigs = [
            Rig(role: .main, link: links[0], status: RigStatus(name: "main")), Rig(role: .follower, link: links[1], status: status),
            Rig(role: .follower, link: links[2], status: RigStatus(name: "Ben"))
        ]
        let seen = Mutex<RigStatus?>(nil), names = Mutex<Set<String>>([]), byMain = Mutex<[RigStatus]>([])
        rigs[2].stateChanged = { state in
            seen.withLock { $0 = state.phones["a"] }
            names.withLock { $0 = Set(state.phones.keys) }
        }
        rigs[0].stateChanged = { state in byMain.withLock { all in state.phones["a"].map { all.append($0) } } }
        rigs.forEach { $0.start() }
        defer { rigs.forEach { $0.stop() } }
        room.connect()
        try await wait { seen.withLock { $0 }?.isReady(for: nil) == true }
        #expect(seen.withLock { $0 }?.name == "Anna")
        #expect(names.withLock { $0 } == ["main", "a"], "not itself")

        let wish = Aim()
        status.aim = wish
        byMain.withLock { $0 = [] }
        rigs[1].update(status)
        try await wait(0.5) { seen.withLock { $0 }?.isReady(for: wish) == true }
        #expect(byMain.withLock { $0 }.allSatisfy { $0.clockError != nil }, "stays in step meanwhile")
    }
}

extension RigTests
{
    @Test func followerTracksThirtyOtherFollowersThroughOneConnection() async throws
    {
        let room = Room()
        let lead = room.join("lead", hostNanoseconds)
        let follower = room.join("self", hostNanoseconds)
        let rig = Rig(role: .follower, link: follower, status: RigStatus(name: "Self"))
        let names = Mutex<Set<String>>([])
        rig.stateChanged = { state in names.withLock { $0 = Set(state.phones.keys) } }
        rig.start()
        defer { rig.stop() }
        follower.changed?([lead.name])
        let plan = RigMessage.plan(nil, RigSettings(), nil)
        follower.received?(try JSONEncoder().encode(plan), lead.name, hostNanoseconds())
        var roster = Dictionary(uniqueKeysWithValues: (1...30).map { ("phone-\($0)", RigStatus(name: "Camera")) })
        roster[follower.name] = RigStatus(name: "Self")
        follower.received?(try JSONEncoder().encode(RigMessage.phones(roster)), lead.name, hostNanoseconds())
        try await wait { names.withLock { $0.count == 31 } }
        #expect(names.withLock { $0.contains("lead") && !$0.contains("self") })
        let remaining = RigMessage.phones([follower.name: RigStatus(name: "Self")])
        follower.received?(try JSONEncoder().encode(remaining), lead.name, hostNanoseconds())
        try await wait { names.withLock { $0 == ["lead"] } }
    }
}

extension RigTests
{
    @Test func thirtyTwoPhonesAgreeOnTakeBoundaries() async throws
    {
        let room = Room()
        let offsets = (0..<32).map { Int64($0) * 3_000_000_123 }
        let links = offsets.enumerated().map { index, offset in
            room.join("phone-\(index)") { hostNanoseconds() + offset }
        }
        let lead = links[0]
        let rigs = links.map { link in
            if link !== lead { link.onlyHears = lead.name }
            return Rig(role: link === lead ? .main : .follower, link: link, status: RigStatus(name: "Camera"), now: link.clock)
        }
        let observations = rigs.map { rig in
            let observation = Heard()
            observation.listen(to: rig)
            rig.start()
            return observation
        }
        defer { rigs.forEach { $0.stop() } }
        lead.changed?(links.dropFirst().map(\.name))
        for follower in links.dropFirst() { follower.changed?([lead.name]) }

        // The room injects independent one-way jitter and drops one in five clock packets.
        try await wait(20) {
            zip(rigs, links).allSatisfy { ($0.shared(at: $1.clock())?.error ?? .max) < 4_000_000 }
        }
        let reference = hostNanoseconds()
        for (rig, offset) in zip(rigs, offsets)
        {
            let estimate = try #require(rig.shared(at: reference + offset))
            #expect(abs(estimate.nanoseconds - reference) <= estimate.error + 1_000)
        }
        rigs[0].record(as: Take.Label(session: "Large rig", number: 1))
        try await wait { observations.allSatisfy { $0.last != nil } }
        let take = try #require(observations[0].last)
        #expect(take.start > hostNanoseconds())
        try await Task.sleep(for: .seconds(2))
        rigs[0].endTake()
        try await wait { observations.allSatisfy { $0.last?.stop != nil } }
        let stop = try #require(observations[0].last?.stop)
        for (observation, offset) in zip(observations, offsets)
        {
            let local = try #require(observation.last)
            let localStop = try #require(local.stop)
            #expect(local.take.id == take.take.id)
            #expect(abs(local.start - offset - take.start) < 5_000_000)
            #expect(abs(localStop - offset - stop) < 5_000_000)
        }
    }
}

extension RigTests
{
    @Test func cleanupNeedsSeparateConsentAndTheConfirmedBatch() async throws
    {
        let folder = URL.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let url = folder.appending(path: "test.mov")
        try Data([4]).write(to: url)
        let shoot = UUID(), take = UUID()
        var saved = SavedSession(id: shoot, name: "Shoot", settings: RigSettings(), leadID: "lead", leadKey: Data())
        try saved.saved(take: take, number: 1, url: url)
        let token = UUID()
        #expect(CleanupOffer(shoot: shoot, recordings: saved.recordings, authorization: token) == nil)
        saved.verified([take: Data(repeating: 1, count: 32)])
        #expect(CleanupOffer(shoot: shoot, recordings: saved.recordings, authorization: nil) == nil)
        let offer = try #require(CleanupOffer(shoot: shoot, recordings: saved.recordings, authorization: token))
        let stale = try #require(CleanupOffer(shoot: shoot, recordings: saved.recordings, authorization: UUID()))
        let room = Room()
        var status = RigStatus(name: "Camera")
        status.sharesShoot = shoot
        let lead = Rig(role: .main, link: room.join("lead", hostNanoseconds), status: RigStatus(name: "Lead"))
        let denied = Rig(role: .follower, link: room.join("denied", hostNanoseconds), status: status)
        status.cleanupOffer = offer
        let allowed = Rig(role: .follower, link: room.join("allowed", hostNanoseconds), status: status)
        let ready = Mutex(false), received = Mutex<[ShootCommand]>([])
        lead.stateChanged = { state in
            ready.withLock { $0 = state.phones["allowed"]?.cleanupOffer == offer && state.phones["denied"]?.sharesShoot == shoot }
        }
        denied.shootCommand = { _ in Issue.record("Transfer permission must not grant cleanup") }
        allowed.shootCommand = { command in received.withLock { $0.append(command) } }
        let rigs = [lead, denied, allowed]
        rigs.forEach { $0.start() }
        defer { rigs.forEach { $0.stop() } }
        room.connect()
        try await wait { ready.withLock { $0 } && allowed.shared(at: hostNanoseconds()) != nil }
        let request = ShootCommand.clearVerified(phone: "allowed", offer: offer)
        denied.broadcast(request)
        lead.broadcast(.clearVerified(phone: "denied", offer: offer))
        lead.broadcast(.clearVerified(phone: "allowed", offer: stale))
        lead.broadcast(request)
        try await wait { received.withLock { !$0.isEmpty } }
        status.cleanupOffer = nil
        allowed.update(status)
        try await wait { !ready.withLock { $0 } }
        lead.broadcast(request)
        try await Task.sleep(for: .milliseconds(100))
        #expect(received.withLock { $0 } == [request])
    }
}
