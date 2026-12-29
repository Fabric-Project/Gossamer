import SwiftUI

struct CancelButton: View
{
    let session: Session

    /// What was trained so far stays if the splat was finished before.
    private var title: String { session.isRefining ? "Stop Here" : "Cancel" }

    var body: some View
    {
        Button(title, systemImage: "xmark") { session.stopWork() }.disabled(!session.canCancel).help(title + " (⌘.)")
    }
}
