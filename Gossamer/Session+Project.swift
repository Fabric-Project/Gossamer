import AppKit
import GossamerCore
import UniformTypeIdentifiers

/// Saving and opening projects
extension Session
{
    /// Saves where it was saved before, or asks for a place.
    func saveProject()
    {
        guard canSaveCameras else
        {
            return
        }
        // Without a finished splat, the one in the project must not get lost.
        if let project, isFinished || !projectHasSplat
        {
            save(to: project, copiesMedia: false)
            return
        }
        let copies = NSButton(checkboxWithTitle: "Copy photos and movies into the project", target: nil, action: nil)
        copies.toolTip = "Otherwise, the project only knows where they are"
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.gossamerProject]
        panel.nameFieldStringValue = suggestedName
        panel.message = isFinished ? "Saves the splat, its cameras and all settings." : "Saves the cameras and all settings."
        panel.accessoryView = Self.padded(copies)
        guard panel.runModal() == .OK, let url = panel.url else
        {
            return
        }
        save(to: url, copiesMedia: copies.state == .on)
    }

    private static func padded(_ view: NSView) -> NSView
    {
        let stack = NSStackView(views: [view])
        stack.edgeInsets = NSEdgeInsets(top: 10, left: 16, bottom: 10, right: 16)
        return stack
    }

    /// Shows a project, with its splat if it has one. Asks only if something is missing.
    func open(_ project: URL)
    {
        guard !isWorking, !isReading, !wouldLoseWork || confirmLosingWork(action: "Open Project") else
        {
            return
        }
        let draft = begin(ImportDraft([project]))
        Task {
            await draft.settled()
            guard self.draft === draft, let check = draft.check, check.missing.isEmpty, draft.cameras.fit?.isGuess == false else
            {
                return
            }
            continueImport()
        }
    }
}
