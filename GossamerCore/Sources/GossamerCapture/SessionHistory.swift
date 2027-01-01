import Foundation

/// Only one shoot is active. Opening another never drops the previous shoot's files.
public struct SessionHistory: Sendable
{
    public private(set) var sessions: [SavedSession]
    public private(set) var activeID: UUID?
    public var active: SavedSession? { activeID == nil ? nil : sessions.first }
    private let file: URL

    public init(file: URL) throws
    {
        self.file = file
        if FileManager.default.fileExists(atPath: file.path)
        {
            sessions = try JSONDecoder().decode([SavedSession].self, from: Data(contentsOf: file))
        }
        else { sessions = [] }
    }

    public mutating func open(_ session: SavedSession) throws
    {
        var next = sessions
        var current = session
        if let index = next.firstIndex(where: { $0.id == session.id })
        {
            let previous = next.remove(at: index)
            guard previous.sameLead(as: session) else { throw CocoaError(.fileReadNoPermission) }
            current = previous
            current.name = session.name
        }
        next.insert(current, at: 0)
        try write(next)
        activeID = current.id
    }

    public mutating func update(_ change: (inout SavedSession) throws -> Void) throws
    {
        guard let activeID else { return }
        try update(activeID, change)
    }

    public mutating func update(_ id: UUID, _ change: (inout SavedSession) throws -> Void) throws
    {
        guard let index = sessions.firstIndex(where: { $0.id == id }) else { return }
        var next = sessions
        try change(&next[index])
        try write(next)
    }

    /// Keep a running shoot's take counter even if its earlier files have been cleared.
    public mutating func finishCleanup(of id: UUID) throws
    {
        if activeID == id
        {
            try update { $0.forgetRecordings() }
        }
        else
        {
            try write(sessions.filter { $0.id != id })
        }
    }

    public mutating func close()
    {
        activeID = nil
    }

    private mutating func write(_ next: [SavedSession]) throws
    {
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try JSONEncoder().encode(next).write(to: file, options: .atomic)
        sessions = next
    }
}
