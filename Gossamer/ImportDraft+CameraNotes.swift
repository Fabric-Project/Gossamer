import GossamerCore
import SwiftUI

extension ImportDraft
{
    /// What is known about the cameras that came along. Empty if none did.
    func cameraNotes(_ check: ImportCheck) -> [ImportNote]
    {
        if let problem = check.camerasProblem
        {
            return [ImportNote(.warning, "\(problem). Gossamer will find the cameras itself.")]
        }
        guard let known = check.known else
        {
            return []
        }
        var notes = missingNotes(check)
        guard usesCameras else
        {
            return notes
        }
        switch cameras
        {
        case .unknown:
            notes.append(ImportNote(.info, "\(known.shots.count) cameras from \(known.tool) will be used."))
        case .failed(let reason):
            notes.append(ImportNote(.warning, "\(reason) Gossamer will find the cameras itself."))
        case .fit(let fit): notes += self.notes(fit, known)
        }
        if let most = known.others.max(), most > 0
        {
            let others = "\(known.others.count == 1 ? "another group" : "\(known.others.count) other groups") of up to \(most) photos"
            notes.append(ImportNote(.info, "\(known.tool) placed \(others) apart from these. The largest group is used."))
        }
        return notes
    }

    private func notes(_ fit: CameraFit, _ known: KnownCameras) -> [ImportNote]
    {
        let noun = kind == .moving ? "movies" : "photos"
        let isComplete = fit.matched == fit.total
        let counts = isComplete ? "all \(fit.total) \(noun)" : "\(fit.matched) of \(fit.total) \(noun)"
        let rest = isComplete ? "That skips finding them." : "The others will be left out."
        var notes = [ImportNote(isComplete ? .good : .warning, "\(known.tool) knows the cameras of \(counts). \(rest)")]
        if fit.isGuess
        {
            notes.append(
                ImportNote(.info, "The names are from another take. Gossamer goes by the parts that agree, and checks that the cameras still fit."))
        }
        return notes
    }

    /// A folder with cameras may be all that was dropped, and tells where the rest is.
    private func missingNotes(_ check: ImportCheck) -> [ImportNote]
    {
        guard !check.missing.isEmpty else
        {
            return []
        }
        let names = check.missing.prefix(3).formatted(.list(type: .and))
        let rest = check.missing.count > 3 ? " and \(check.missing.count - 3) more" : ""
        return [ImportNote(.warning, "\(names)\(rest) can't be found where the cameras say. Add the folder that has them.")]
    }
}
