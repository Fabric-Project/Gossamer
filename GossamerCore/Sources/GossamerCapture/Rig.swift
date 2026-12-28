import Foundation

/// A recording that all phones make together, by the main phone's clock.
public struct Take: Codable, Sendable, Equatable {
    public var id: UUID
    /// In nanoseconds of the main phone's clock. `stop` is nil until someone presses the button.
    public var start: Int64
    public var stop: Int64?
    /// `start` by the main phone's calendar
    public var date: Date

    public init(id: UUID = UUID(), start: Int64, stop: Int64? = nil, date: Date) { (self.id, self.start, self.stop, self.date) = (id, start, stop, date) }
}

/// What the main phone decides for all.
public struct RigSettings: Codable, Sendable, Equatable {
    public enum Second: String, Codable, Sendable, CaseIterable { case telephoto, ultraWide, none }
    /// The camera next to the wide one, if the phone can run it. Ultra wide shows more of the scene, and its frames are easier to place.
    public var second = Second.ultraWide
    public var frameRate = 30
    /// Exposures are at most 1/`shutter` s, for blurred frames are no use.
    public var shutter = 120
    public init() {}
}

/// How one phone is doing.
public struct RigStatus: Codable, Sendable, Equatable {
    public enum Activity: String, Codable, Sendable { case preparing, ready, armed, recording, saving, failed }
    public var name: String
    public var activity = Activity.preparing
    /// The take that it is in, or the last one that it saved
    public var take: UUID?
    /// By how many nanoseconds its idea of the main phone's clock may be wrong. Nil if it doesn't know it yet.
    public var clockError: Int64?
    public var freeBytes: Int64 = 0
    /// From 0 to 1
    public var battery: Float?
    public var droppedFrames = 0
    /// What a person should know, such as that the phone is hot
    public var note: String?
    public init(name: String) { self.name = name }
}

enum RigMessage: Codable, Equatable {
    /// Asks for the time. Carries when, so that the answer needs no list of open questions.
    case ask(sent: Int64)
    case tell(sent: Int64, received: Int64, replied: Int64)
    /// How things should be, repeated every second: a lost message does no harm.
    case plan(Take?, RigSettings)
    case status(RigStatus)
}

/// Carries messages between phones that found each other. Calls back on any thread.
public protocol RigLink: AnyObject, Sendable {
    /// To everyone without a name in `to`. Unreliable messages may get lost, but never wait for others.
    func send(_ data: Data, to: String?, reliable: Bool)
    var received: (@Sendable (_ data: Data, _ from: String, _ at: Int64) -> Void)? { get set }
    /// Everyone connected
    var changed: (@Sendable ([String]) -> Void)? { get set }
}

/// For a phone on its own
public final class NoLink: RigLink, @unchecked Sendable {
    public var received: (@Sendable (Data, String, Int64) -> Void)?
    public var changed: (@Sendable ([String]) -> Void)?
    public init() {}
    public func send(_ data: Data, to: String?, reliable: Bool) {}
}

/// Phones that record together. One leads; the others follow its clock and its takes.
public final class Rig: @unchecked Sendable { // Everything happens on `queue`.
    public enum Role: Sendable { case main, follower }

    /// A take by this phone's own clock
    public struct LocalTake: Sendable, Equatable {
        public var take: Take
        public var start: Int64
        public var stop: Int64?
        /// By how much `start` may be wrong
        public var error: Int64
    }

    public struct State: Sendable {
        /// Everyone else
        public var phones: [String: RigStatus] = [:]
        public var clockError: Int64?
        /// Whether a take is going on, or ended so recently that the next one can't start yet. Only the main phone knows.
        public var hasTake = false
    }

    /// Long enough for a message to arrive, even if it has to be sent again, and for all to get ready
    static let headStart: Int64 = 1_500_000_000
    /// For a phone on its own, which only has to get itself ready
    private static let ownHeadStart: Int64 = 500_000_000
    private static let stopDelay: Int64 = 250_000_000
    /// How long followers that missed the end of a take can still hear of it
    private static let stopReminder: Int64 = 3_000_000_000
    /// How long a phone on its own gets to end a take by itself, once it is over
    private static let ownStopReminder: Int64 = 600_000_000

    public let role: Role
    private let link: any RigLink
    private let now: @Sendable () -> Int64
    private let queue = DispatchQueue(label: "graphics.fabric.gossamer.rig", qos: .userInitiated)
    private var clock = SharedClock()
    private var state = State()
    private var take: Take?, settings = RigSettings(), own: RigStatus
    private var timer: DispatchSourceTimer?, ticks = 0
    /// Who leads, for a follower, and whose clock it learned. They differ while the main phone is away.
    private var main: String?, clockOwner: String?

    /// The take that should be going on, nil when it is over. Followers hear it only once they know the main phone's clock.
    public var takeChanged: (@Sendable (LocalTake?) -> Void)?
    public var settingsChanged: (@Sendable (RigSettings) -> Void)?
    public var stateChanged: (@Sendable (State) -> Void)?

    public init(role: Role, link: any RigLink, status: RigStatus, now: @escaping @Sendable () -> Int64 = hostNanoseconds) {
        (self.role, self.link, own, self.now) = (role, link, status, now)
    }

    public func start() {
        link.received = { [weak self] data, from, at in
            guard let self else { return }
            queue.async { self.receive(data, from, at) }
        }
        link.changed = { [weak self] names in
            guard let self else { return }
            queue.async { self.connected(names) }
        }
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now(), repeating: .milliseconds(50), leeway: .milliseconds(5))
        timer.setEventHandler { [weak self] in self?.tick() }
        queue.async { self.timer = timer; timer.resume() }
    }

    public func stop() {
        (link.received, link.changed) = (nil, nil)
        queue.async { self.timer?.cancel(); self.timer = nil }
    }

    // MARK: For the main phone

    /// All start together, a moment from now.
    public func record() {
        queue.async { [self] in
            guard role == .main, take == nil else { return }
            let headStart = state.phones.isEmpty ? Self.ownHeadStart : Self.headStart
            take = Take(start: now() + headStart, date: Date().addingTimeInterval(Double(headStart) / 1e9))
            announce()
        }
    }

    public func endTake() {
        queue.async { [self] in
            guard role == .main, var take, take.stop == nil else { return }
            let now = now(), stop = max(now + Self.stopDelay, take.start)
            take.stop = stop
            self.take = take
            announce()
            // Followers that missed it hear of it again with every plan, so it stays known for a while.
            let reminder = state.phones.isEmpty ? stop - now + Self.ownStopReminder : Self.stopReminder
            queue.asyncAfter(deadline: .now() + .nanoseconds(Int(reminder))) { [self] in forgetTake(take.id) }
        }
    }

    private func forgetTake(_ id: UUID) {
        guard take?.id == id else { return }
        take = nil
        announce()
    }

    public func change(_ settings: RigSettings) {
        queue.async { [self] in
            guard role == .main, settings != self.settings else { return }
            self.settings = settings
            settingsChanged?(settings)
            send(.plan(take, settings), reliable: true)
        }
    }

    private func announce() {
        send(.plan(take, settings), reliable: true)
        tellTake()
        state.hasTake = take != nil
        stateChanged?(state)
    }

    // MARK: For all

    /// Tells the others how this phone is doing.
    public func update(_ status: RigStatus) { queue.async { [self] in own = status } }

    /// The time by the main phone's clock when this one's says `host`, and by how much that may be wrong. Nil if not known yet.
    public func shared(at host: Int64) -> (nanoseconds: Int64, error: Int64)? {
        queue.sync { role == .main ? (host, 0) : clock.offset(at: host).map { (host + $0.nanoseconds, $0.error) } }
    }

    private var told: LocalTake?

    private func tellTake() {
        guard let take else {
            if told != nil { told = nil; takeChanged?(nil) }
            return
        }
        guard let offset = role == .main ? (0, 0) : clock.offset(at: now()) else { return } // Told once the clock is known
        // A take that already runs keeps the start it was given.
        let same = told.flatMap { $0.take.id == take.id ? $0 : nil }
        if let same, same.take.stop == take.stop { return }
        let local = LocalTake(take: take, start: same?.start ?? take.start - offset.0, stop: take.stop.map { $0 - offset.0 }, error: same?.error ?? offset.1)
        told = local
        takeChanged?(local)
    }

    private func tick() {
        defer { ticks += 1 }
        if role == .follower, let main {
            // Quickly at first, then only against drift
            if clock.count < 20 || ticks % 10 == 0 { send(.ask(sent: now()), to: main, reliable: false) }
            let error = clock.offset(at: now())?.error
            if ticks % 10 == 0, error != state.clockError { state.clockError = error; stateChanged?(state) }
            tellTake()
        }
        guard ticks % 20 == 0 else { return }
        if role == .main { send(.plan(take, settings), reliable: true) }
        own.clockError = role == .main ? 0 : clock.offset(at: now())?.error
        send(.status(own), reliable: true)
    }

    private func send(_ message: RigMessage, to: String? = nil, reliable: Bool) {
        guard to != nil || !state.phones.isEmpty || main != nil, let data = try? JSONEncoder().encode(message) else { return }
        link.send(data, to: to, reliable: reliable)
    }

    private func connected(_ names: [String]) {
        state.phones = Dictionary(uniqueKeysWithValues: names.map { ($0, state.phones[$0] ?? RigStatus(name: $0)) })
        if let main, !names.contains(main) { self.main = nil }
        stateChanged?(state)
        if role == .main { send(.plan(take, settings), reliable: true) }
    }

    private func receive(_ data: Data, _ from: String, _ at: Int64) {
        guard let message = try? JSONDecoder().decode(RigMessage.self, from: data) else { return }
        switch message {
        case .ask(let sent):
            guard role == .main, let answer = try? JSONEncoder().encode(RigMessage.tell(sent: sent, received: at, replied: now())) else { return }
            link.send(answer, to: from, reliable: false)
        case .tell(let sent, let received, let replied):
            guard role == .follower, from == main else { return }
            clock.add(ClockExchange(sent: sent, received: received, replied: replied, returned: at))
            tellTake()
        case .plan(let take, let settings):
            guard role == .follower else { return }
            main = from
            if clockOwner != from { (clock, clockOwner) = (SharedClock(), from) } // The same one after a break still has the same clock.
            if settings != self.settings { self.settings = settings; settingsChanged?(settings) }
            self.take = take
            tellTake()
        case .status(let status):
            guard state.phones[from] != nil else { return }
            state.phones[from] = status
            stateChanged?(state)
        }
    }
}
