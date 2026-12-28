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
        if check.turned.isEmpty
        {
            let isKnown = check.movies.allSatisfy { $0.hasTurned == false }
            notes.append(
                isKnown ? ImportNote(.good, "All cameras stood still.") : ImportNote(.info, "The cameras must stand still while they film."))
        }
        else
        {
            notes.append(
                ImportNote(.warning, "\(check.turned.formatted(.list(type: .and))) moved. A moving splat needs cameras that stand still."))
        }
        if check.movies.count < 4
        {
            notes.append(ImportNote(.info, "With 4 or more movies, less will be missing or blurry."))
        }
        let rates = Set(check.movies.map { ($0.frameRate * 100).rounded() / 100 }).sorted()
        if rates.count > 1
        {
            let slowest = rates[0].formatted()
            notes.append(ImportNote(.info, "The movies have different frame rates. The splat plays at \(slowest) frames per second or less."))
        }
        return notes
    }

    private var lineUpNote: ImportNote
    {
        switch lineUp
        {
        case .checking: return ImportNote(.waiting, "Lining up the movies in time…")
        case .failed(let reason): return ImportNote(.problem, reason + " If all cameras started together, choose First Frames below.")
        case .done(let movies, _):
            let shared = "They share \(String(format: "%.1f", movies.length)) seconds."
            switch movies.clock
            {
            case .sound: return ImportNote(.good, "Lined up by their sound. \(shared)")
            case .timecode: return ImportNote(.good, "Lined up by timecode. \(shared)")
            case .firstFrames:
                return ImportNote(
                    .info, "Lined up by their first frames. \(shared) Check a fast movement in the timeline, where each movie can be nudged.")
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
