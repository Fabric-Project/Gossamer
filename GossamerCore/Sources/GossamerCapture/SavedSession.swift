import Foundation
import GossamerCore

/// A local index of this phone's files. It never records who else attended or grants transfer permission.
public struct SavedSession: Codable, Identifiable, Sendable
{
    public let id: UUID
    public let created: Date
    public var name: String
    public var settings: RigSettings
    public let leadID: String
    private let leadKey: Data
    private var lastNumber = 0
    public private(set) var recordings: [SavedRecording] = []

    public init(id: UUID, name: String, settings: RigSettings, leadID: String, leadKey: Data)
    {
        self.id = id
        self.created = Date()
        self.name = name
        self.settings = settings
        self.leadID = leadID
        self.leadKey = leadKey
    }

    public var session: NetworkRigLink.Session { .init(name: name, id: id.uuidString) }
    public var nextTake: Take.Label { .init(session: name, number: lastNumber + 1) }

    public func belongs(to phone: String, key: Data) -> Bool
    {
        leadID == phone && leadKey == key
    }

    func sameLead(as other: SavedSession) -> Bool
    {
        belongs(to: other.leadID, key: other.leadKey)
    }

    public mutating func heard(_ number: Int)
    {
        lastNumber = max(lastNumber, number)
    }

    public mutating func saved(take: UUID, number: Int, url: URL) throws
    {
        let recording = try SavedRecording(take: take, number: number, url: url)
        heard(number)
        recordings.removeAll { $0.take == take }
        recordings.append(recording)
    }

    public mutating func verified(_ digests: [UUID: Data])
    {
        for index in recordings.indices
        {
            if let digest = digests[recordings[index].take] { recordings[index].digest = digest }
        }
    }

    mutating func forgetRecordings()
    {
        recordings.removeAll()
    }

    /// Verify the entire selection before removing any files, including files edited outside Capture.
    public func checkedFiles(_ selection: [SavedRecording], in folder: URL) throws -> [URL]
    {
        let available = recordings.filter { $0.movie(in: folder) != nil }
        guard !selection.isEmpty, selection.count == available.count,
            Set(selection.map(\.take)) == Set(available.map(\.take)) else { throw CocoaError(.fileNoSuchFile) }
        return try selection.map { recording in
            guard recordings.contains(recording), let digest = recording.digest, let movie = recording.movie(in: folder),
                try movie.matchesDigest(digest) else { throw CocoaError(.fileReadCorruptFile) }
            return movie.url
        }
    }

    public func movies(in folder: URL) -> [ShootMovie]
    {
        recordings.compactMap { $0.movie(in: folder) }
    }
}
