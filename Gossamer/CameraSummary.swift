import GossamerCore
import SwiftUI

/// Says where the cameras are known from, with the way to look for them anyway. Shows nothing if they aren't known.
struct CameraSummary: View
{
    let session: Session

    var body: some View
    {
        if let source = session.cameraSource
        {
            HStack {
                Text("Cameras")
                Spacer()
                Text(source.name).foregroundStyle(.secondary)
                Button("Find Again", systemImage: "arrow.clockwise") { session.forgetCameras() }.labelStyle(.iconOnly).buttonStyle(.borderless)
                    .help("Work out anew where the pictures were taken")
            }
            .help(source.explanation)
        }
    }
}
