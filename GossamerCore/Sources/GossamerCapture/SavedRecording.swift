import Foundation
import GossamerCore

/// Rebuild URLs after an app container move. A replacement with a reused name is a different recording.
public struct SavedRecording: Codable, Sendable, Equatable
{
    public let take: UUID
    public let number: Int
    public let filename: String
    private let created: Date
    private let bytes: Int
    var digest: Data?
    public var verified: Bool { digest != nil }

    public func matches(filename: String, created: Date, bytes: Int64) -> Bool
    {
        self.filename == filename && self.created == created && self.bytes == bytes
    }

    init(take: UUID, number: Int, url: URL) throws
    {
        let values = try url.resourceValues(forKeys: [.creationDateKey, .fileSizeKey])
        guard let created = values.creationDate, let bytes = values.fileSize else { throw CocoaError(.fileReadUnknown) }
        self.take = take
        self.number = number
        self.filename = url.lastPathComponent
        self.created = created
        self.bytes = bytes
    }

    func movie(in folder: URL) -> ShootMovie?
    {
        let url = folder.appending(path: filename)
        guard url.lastPathComponent == filename, url.pathExtension == "mov",
            let values = try? url.resourceValues(forKeys: [.creationDateKey, .fileSizeKey, .isRegularFileKey, .isSymbolicLinkKey]),
            values.isRegularFile == true, values.isSymbolicLink != true,
            values.creationDate == created, values.fileSize == bytes else { return nil }
        return ShootMovie(take: take, number: number, url: url)
    }
}
