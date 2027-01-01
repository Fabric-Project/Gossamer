import Foundation
import GossamerCapture

extension CaptureModel
{
    struct SessionGroup: Identifiable
    {
        let session: SavedSession
        let files: [Saved]
        let recordings: [SavedRecording]

        var id: UUID { session.id }
        var bytes: Int64 { files.reduce(0) { $0 + $1.bytes } }
        var verified: Bool { !recordings.isEmpty && recordings.allSatisfy(\.verified) }
    }

    var sessionGroups: [SessionGroup]
    {
        let byName = Dictionary(uniqueKeysWithValues: takes.map { ($0.url.lastPathComponent, $0) })
        return (history?.sessions ?? []).compactMap { session in
            var files: [Saved] = []
            var recordings: [SavedRecording] = []
            for recording in session.recordings.reversed()
            {
                guard let file = byName[recording.filename],
                    recording.matches(filename: file.url.lastPathComponent, created: file.date, bytes: file.bytes)
                else { continue }
                files.append(file)
                recordings.append(recording)
            }
            return files.isEmpty ? nil : SessionGroup(session: session, files: files, recordings: recordings)
        }
    }
}
