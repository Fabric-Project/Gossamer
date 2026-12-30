import GossamerCore
import SwiftUI

/// The cameras that came along with the media, and whether they are used. Shows nothing if there are none.
struct CamerasRow: View
{
    let session: Session
    let isChoosing: Bool

    var body: some View
    {
        if let check = session.imported?.check
        {
            if let problem = check.camerasProblem
            {
                Label("Cameras can't be read", systemImage: "exclamationmark.triangle.fill").foregroundStyle(.orange).help(problem)
            }
            else if let known = check.known, known.folder.pathExtension != SavedCameras.projectExtension
            {
                row(known)
            }
        }
    }

    private func row(_ known: KnownCameras) -> some View
    {
        HStack {
            Label {
                VStack(alignment: .leading, spacing: 1) {
                    Text(known.name).lineLimit(1).truncationMode(.middle)
                    Text("\(known.tool) cameras").font(.caption).foregroundStyle(.secondary)
                }
            } icon: {
                Image(systemName: "camera.viewfinder")
            }
            Spacer()
            state
        }
        .help(explanation(known))
        .contextMenu {
            Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([known.folder]) }
            if session.imported?.usesCameras == true
            {
                Button("Don't Use These Cameras") { session.forgetCameras() }.disabled(!isChoosing)
            }
        }
    }

    @ViewBuilder private var state: some View
    {
        if let fit = session.given
        {
            Text(fit.matched == fit.total ? fit.total.formatted() : "\(fit.matched.formatted()) of \(fit.total.formatted())")
                .foregroundStyle(.secondary).monospacedDigit()
        }
        else if session.givenProblem != nil
        {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange).accessibilityLabel("Can't be used")
        }
        else if session.imported?.usesCameras == false
        {
            Button("Use") { session.useCameras() }.controlSize(.small).disabled(!isChoosing)
        }
    }

    private func explanation(_ known: KnownCameras) -> String
    {
        if let problem = session.givenProblem
        {
            return "\(problem). Gossamer will find the cameras itself."
        }
        return session.given == nil ? "Not used. Gossamer will find the cameras itself." : known.folder.path
    }
}
