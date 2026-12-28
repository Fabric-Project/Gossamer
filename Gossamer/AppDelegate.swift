import SwiftUI

@MainActor final class AppDelegate: NSObject, NSApplicationDelegate
{
    var session: Session?
    {
        didSet
        {
            if !waiting.isEmpty
            {
                session?.add(waiting)
                waiting = []
            }
        }
    }
    /// Files that came before the window did.
    private var waiting: [URL] = []

    /// Photos dropped on the icon in the Dock, or opened with Gossamer.
    func application(_ application: NSApplication, open urls: [URL])
    {
        if let session
        {
            session.add(urls)
        }
        else
        {
            waiting += urls
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool
    {
        true
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply
    {
        guard let session, session.wouldLoseWork else
        {
            return .terminateNow
        }
        return session.confirmLosingWork(action: "Quit") ? .terminateNow : .terminateCancel
    }
}
