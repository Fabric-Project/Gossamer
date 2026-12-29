import GossamerCore
import SwiftUI
import simd

/// What lies on top of the scene, where nothing else covers it
struct SceneArea: View
{
    @Bindable var session: Session

    var body: some View
    {
        Color.clear
            .overlay {
                if !session.hasCameras
                {
                    VStack(spacing: 8) {
                        Image(systemName: "camera.metering.center.weighted").font(.system(size: 34))
                        Text(session.isWorking ? "Looking for the cameras…" : "The cameras and the splat will appear here")
                    }
                    .foregroundStyle(.white.opacity(0.55)).allowsHitTesting(false)
                }
            }
            .overlay(alignment: .bottom) {
                if session.isRecorded
                {
                    Text("As recorded by the phone, with what LiDAR saw. Not refined yet.").font(.callout).padding(.horizontal, 10).padding(
                        .vertical, 6
                    ).background(.regularMaterial, in: .capsule).padding(10)
                }
            }
            .overlay(alignment: .bottom) { if session.hasClip { Player(session: session).padding(10) } }
            .overlay(alignment: .topLeading) { if let photo = session.selection { PhotoCard(session: session, index: photo).padding(10) } }
    }
}
