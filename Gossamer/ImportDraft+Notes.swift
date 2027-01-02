import GossamerCore
import SwiftUI

extension ImportDraft
{
    /// What to know before going on. What stands in the way comes with what to do about it.
    var notes: [ImportNote]
    {
        guard let check else
        {
            return []
        }
        var notes = cameraNotes(check) + (kind == .moving ? movingNotes(check) : stillNotes(check))
        if !check.unreadable.isEmpty
        {
            notes.append(ImportNote(.warning, "Can't read \(check.unreadable.formatted(.list(type: .and))). The rest will be used."))
        }
        return notes
    }

    private func movingNotes(_ check: ImportCheck) -> [ImportNote]
    {
        var notes = [lineUpNote]
        if check.moved.isEmpty
        {
            let isKnown = check.movies.allSatisfy { $0.hasMoved == false }
            notes.append(
                isKnown ? ImportNote(.good, "Cameras appear to be stationary.") : ImportNote(.info, "If the cameras moved, turn on Cameras Moved in the next step."))
        }
        else
        {
            let count = check.moved.count
            let who = count == check.movies.count ? "All cameras" : "\(count) of \(check.movies.count) cameras"
            notes.append(ImportNote(.good, "\(who) appear to have moved. Camera pose calculated every frame for those."))
        }
        if check.movies.count < 4
        {
            notes.append(ImportNote(.info, "With 4 or more movies, less will be missing or blurry."))
        }
        let rates = Set(check.movies.map { ($0.frameRate * 100).rounded() / 100 }).sorted()
        if rates.count > 1
        {
            let slowest = check.movies.filter { ($0.frameRate * 100).rounded() / 100 == rates[0] }.map(\.url.lastPathComponent)
            let names = slowest.formatted(.list(type: .and))
            notes.append(
                ImportNote(
                    .info,
                    "The splat uses \(rates[0].formatted()) frames per second of every movie, because \(names) \(slowest.count == 1 ? "has" : "have") no more."))
        }
        return notes
    }

    private var lineUpNote: ImportNote
    {
        switch lineUp
        {
        case .checking: return ImportNote(.waiting, "Synchronizing the movies…")
        case .failed(let reason): return ImportNote(.problem, reason + " If all cameras started together, set Synchronization to None.")
        case .done(let movies, _):
            let shared = "\(String(format: "%.1f", movies.length)) seconds in common."
            let heard = movies.movies(by: .sound)
            switch movies.clock
            {
            case .timecode where !heard.isEmpty, .sound where heard.count < movies.fileCount:
                let names = heard.count > 3 ? "\(heard.count) movies" : heard.map(\.lastPathComponent).joined(separator: ", ")
                return ImportNote(.good, "Synchronized by timecode, and \(names) by sound. \(shared)")
            case .sound: return ImportNote(.good, "Synchronized by sound. \(shared)")
            case .timecode: return ImportNote(.good, "Synchronized by timecode. \(shared)")
            case .firstFrames:
                return ImportNote(
                    .info, "Not synchronized. \(shared) Check a fast movement in the timeline, where each movie can be nudged.")
            }
        }
    }

    private func stillNotes(_ check: ImportCheck) -> [ImportNote]
    {
        var notes: [ImportNote] = []
        if let problem = check.obstacle(to: .still)
        {
            notes.append(ImportNote(.problem, problem))
        }
        else if check.movies.isEmpty, check.photos.count < 50
        {
            notes.append(ImportNote(.warning, "With fewer than 50 photos, some may be left out, and parts may be missing or blurry."))
        }
        if !check.captures.isEmpty
        {
            let contents = check.captures[0].contents
            notes.append(
                ImportNote(.good, "From Gossamer Capture\(contents.isEmpty ? "" : ", with \(contents)"). That helps to place the pictures."))
        }
        if !check.movies.isEmpty
        {
            notes.append(ImportNote(.info, "The sharpest frames of \(check.movies.count == 1 ? "the movie" : "each movie") become photos."))
        }
        if check.movies.count + (check.photos.isEmpty ? 0 : 1) > 1
        {
            notes.append(ImportNote(.info, "All of it must show the same place, with nothing moved in between."))
        }
        return notes
    }
}
