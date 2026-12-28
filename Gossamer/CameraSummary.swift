import GossamerCore
import SwiftUI

/// Says that the cameras are known already, with the way to look for them anyway. Shows nothing if they aren't.
struct CameraSummary: View
{
    let session: Session

    var body: some View
    {
        if let source = session.cameraSource
        {
            HStack(alignment: .firstTextBaseline) {
                VStack(alignment: .leading, spacing: 3) {
                    Label("Cameras are known", systemImage: "camera.viewfinder").font(.callout.weight(.medium))
                    Text(source).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
                Spacer()
                Button("Find Again") { session.forgetCameras() }.controlSize(.small).disabled(session.isReading)
                    .help("Work out where the pictures were taken from the start")
            }
        }
    }
}
