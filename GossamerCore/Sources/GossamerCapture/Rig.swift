import Foundation

/// Phones that record together. One leads; the others follow its clock and its takes.
public final class Rig: @unchecked Sendable
{ // Everything happens on `queue`.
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
    private let probeTick = Int.random(in: 0..<10)
    private var lastStatus: RigStatus?
    private var rosterChanged = false
    private var rosterScheduled = false
    private var clock = SharedClock()
    private var state = State()
    private var take: Take?, settings = RigSettings(), aim: Aim?, own: RigStatus
    /// Whether a follower heard of any plan yet
    private var hasPlan = false
    private var timer: DispatchSourceTimer?, ticks = 0
    /// Who leads, for a follower, and whose clock it learned. They differ while the main phone is away.
    private var main: String?, clockOwner: String?

    /// The take that should be going on, nil when it is over. Followers hear it only once they know the main phone's clock.
    public var takeChanged: (@Sendable (LocalTake?) -> Void)?
    public var settingsChanged: (@Sendable (RigSettings) -> Void)?
    /// Only for followers. The main phone knows what it wants.
    public var aimChanged: (@Sendable (Aim?) -> Void)?
    public var stateChanged: (@Sendable (State) -> Void)?

    public init(role: Role, link: any RigLink, status: RigStatus, now: @escaping @Sendable () -> Int64 = hostNanoseconds)
    {
        self.role = role
        self.link = link
        own = status
        self.now = now
    }

    public var shootCommand: (@Sendable (ShootCommand) -> Void)?

    public func broadcast(_ command: ShootCommand)
    {
        queue.async { [self] in
            guard role == .main else { return }
            switch command
            {
            case .send(let shoot, _, _, _, _):
                for (peer, status) in state.phones where status.sharesShoot == shoot
                {
                    send(.transfer(command), to: peer, reliable: true)
                }
            case .clearVerified(let phone, let offer):
                guard state.phones[phone]?.cleanupOffer == offer else { return }
                send(.transfer(command), to: phone, reliable: true)
            case .cancel:
                send(.transfer(command), reliable: true)
            }
        }
    }

    public func start()
    {
        link.received = { [weak self] data, from, at in
            guard let self else
            {
                return
            }
            queue.async { self.receive(data, from, at) }
        }
        link.changed = { [weak self] names in
            guard let self else
            {
                return
            }
            queue.async { self.connected(names) }
        }
        let timer = DispatchSource.makeTimerSource(queue: queue)
        // Spread both the initial 20 Hz sampling burst and the later 2 Hz probes.
        let phase = role == .follower ? Int.random(in: 0..<50) : 0
        timer.schedule(deadline: .now() + .milliseconds(phase), repeating: .milliseconds(50), leeway: .milliseconds(5))
        timer.setEventHandler { [weak self] in self?.tick() }
        queue.async {
            self.timer = timer
            timer.resume()
        }
    }

    public func stop()
    {
        link.received = nil
        link.changed = nil
        queue.async {
            self.timer?.cancel()
            self.timer = nil
        }
    }

    // MARK: For the main phone

    /// All start together, a moment from now.
    public func record(as label: Take.Label? = nil)
    {
        queue.async { [self] in
            guard role == .main, take == nil else
            {
                return
            }
            let headStart = state.phones.isEmpty ? Self.ownHeadStart : Self.headStart
            take = Take(start: now() + headStart, date: Date().addingTimeInterval(Double(headStart) / 1e9), label: label)
            announce()
        }
    }

    public func endTake()
    {
        queue.async { [self] in
            guard role == .main, var take, take.stop == nil else
            {
                return
            }
            let now = now()
            let stop = max(now + Self.stopDelay, take.start)
            take.stop = stop
            self.take = take
            announce()
            // Followers that missed it hear of it again with every plan, so it stays known for a while.
            let reminder = state.phones.isEmpty ? stop - now + Self.ownStopReminder : Self.stopReminder
            queue.asyncAfter(deadline: .now() + .nanoseconds(Int(reminder))) { [self, id = take.id] in forgetTake(id) }
        }
    }

    private func forgetTake(_ id: UUID)
    {
        guard take?.id == id else
        {
            return
        }
        take = nil
        announce()
    }

    public func change(_ settings: RigSettings)
    {
        queue.async { [self] in
            guard role == .main, settings != self.settings else
            {
                return
            }
            self.settings = settings
            settingsChanged?(settings)
            send(.plan(take, settings, aim), reliable: true)
        }
    }

    /// Has all others focus on the middle of their pictures and expose for it, or follow the scene again.
    public func aim(_ new: Aim?)
    {
        queue.async { [self] in
            guard role == .main, new != aim else
            {
                return
            }
            aim = new
            send(.plan(take, settings, aim), reliable: true)
        }
    }

    private func announce()
    {
        send(.plan(take, settings, aim), reliable: true)
        tellTake()
        state.hasTake = take != nil
        stateChanged?(state)
    }

    // MARK: For all

    /// Tells the others how this phone is doing.
    public func update(_ status: RigStatus)
    {
        queue.async { [self] in
            let changed = own.sharesShoot != status.sharesShoot || own.isSending != status.isSending
                || own.aim != status.aim || own.isAiming != status.isAiming
                || own.transfer != status.transfer && status.isSending != true
                || own.cleanupOffer != status.cleanupOffer || own.cleanupResult != status.cleanupResult
                || own.isCleaning != status.isCleaning
            own = status
            own.clockError = clockError
            if changed, role == .follower { publishStatus() }
        }
    }

    /// The time by the main phone's clock when this one's says `host`, and by how much that may be wrong. Nil if not known yet.
    public func shared(at host: Int64) -> (nanoseconds: Int64, error: Int64)?
    {
        queue.sync { role == .main ? (host, 0) : clock.offset(at: host).map { (host + $0.nanoseconds, $0.error) } }
    }

    private var told: LocalTake?

    private func tellTake()
    {
        guard let take else
        {
            if told != nil
            {
                told = nil
                takeChanged?(nil)
            }
            return
        }
        guard let offset = role == .main ? (0, 0) : clock.offset(at: now()) else
        {
            return
        } // Told once the clock is known
        // A take that already runs keeps the start it was given.
        let same = told.flatMap { $0.take.id == take.id ? $0 : nil }
        if let same, same.take.stop == take.stop
        {
            return
        }
        // The clock estimate may have changed since arming. A cancelled countdown has zero duration at minimum.
        let start = same?.start ?? take.start - offset.0
        let local = LocalTake(
            take: take, start: start, stop: take.stop.map { max(start, $0 - offset.0) }, error: same?.error ?? offset.1)
        told = local
        takeChanged?(local)
    }

    private func tick()
    {
        defer { ticks += 1 }
        if role == .follower, let main
        {
            // Quickly at first, then only against drift
            if clock.count < 20 || ticks % 10 == probeTick
            {
                send(.ask(sent: now()), to: main, reliable: false)
            }
            let error = clock.offset(at: now())?.error
            if ticks % 10 == 0, error != state.clockError
            {
                state.clockError = error
                stateChanged?(state)
            }
            tellTake()
        }
        guard ticks % 20 == 0 else
        {
            return
        }
        if role == .main
        {
            send(.plan(take, settings, aim), reliable: true)
        }
        own.clockError = clockError
        publishStatus()
        passOn()
    }

    private func publishStatus()
    {
        guard !state.phones.isEmpty, own != lastStatus else { return }
        lastStatus = own
        send(.status(own), reliable: true)
    }

    private var clockError: Int64? { role == .main ? 0 : clock.offset(at: now())?.error }

    private func passOn()
    {
        if role == .main, rosterChanged, !state.phones.isEmpty
        {
            rosterChanged = false
            send(.phones(state.phones), reliable: true)
        }
    }

    private func heard(_ status: RigStatus, of phone: String)
    {
        guard let old = state.phones[phone], old != status else
        {
            return
        }
        state.phones[phone] = status
        stateChanged?(state)
        guard role == .main else { return }
        rosterChanged = true
        // Coalesce simultaneous changes from a whole rig into one roster.
        if !rosterScheduled, old.activity != status.activity || old.aim != status.aim || old.isAiming != status.isAiming
        {
            rosterScheduled = true
            queue.asyncAfter(deadline: .now() + .milliseconds(30)) { [weak self] in
                self?.rosterScheduled = false
                self?.passOn()
            }
        }
    }

    private func send(_ message: RigMessage, to: String? = nil, reliable: Bool)
    {
        guard to != nil || !state.phones.isEmpty || main != nil, let data = try? JSONEncoder().encode(message) else
        {
            return
        }
        link.send(data, to: to, reliable: reliable)
    }

    private func connected(_ names: [String])
    {
        state.phones = Dictionary(uniqueKeysWithValues: names.map { ($0, state.phones[$0] ?? RigStatus(name: $0)) })
        if let main, !names.contains(main)
        {
            self.main = nil
        }
        stateChanged?(state)
        lastStatus = nil
        if role == .main
        {
            send(.plan(take, settings, aim), reliable: true)
            rosterChanged = true
            passOn()
        }
        own.clockError = clockError
        publishStatus()
    }

    private func receive(_ data: Data, _ from: String, _ at: Int64)
    {
        guard let message = try? JSONDecoder().decode(RigMessage.self, from: data) else
        {
            return
        }
        switch message
        {
        case .ask(let sent):
            guard role == .main, let answer = try? JSONEncoder().encode(RigMessage.tell(sent: sent, received: at, replied: now())) else
            {
                return
            }
            link.send(answer, to: from, reliable: false)
        case .tell(let sent, let received, let replied):
            guard role == .follower, from == main else
            {
                return
            }
            clock.add(ClockExchange(sent: sent, received: received, replied: replied, returned: at))
            tellTake()
        case .plan(let take, let settings, let aim):
            guard role == .follower else
            {
                return
            }
            main = from
            if clockOwner != from
            {
                clock = SharedClock()
                clockOwner = from
            } // The same one after a break still has the same clock.
            if settings != self.settings
            {
                self.settings = settings
                settingsChanged?(settings)
            }
            if aim != self.aim || !hasPlan
            {
                self.aim = aim
                aimChanged?(aim)
            }
            hasPlan = true
            self.take = take
            tellTake()
        case .transfer(let command):
            guard role == .follower, from == main else { return }
            if case .clearVerified(let phone, let offer) = command
            {
                guard phone == link.localID, own.cleanupOffer == offer else { return }
            }
            shootCommand?(command)
        case .status(let status):
            heard(status, of: from)
        case .phones(let all):
            guard role == .follower, from == main else
            {
                return
            }
            var phones = all
            phones[link.localID] = nil
            phones[from] = state.phones[from]
            if phones != state.phones
            {
                state.phones = phones
                stateChanged?(state)
            }
        }
    }
}
