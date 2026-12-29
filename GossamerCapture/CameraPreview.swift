import AVFoundation
import GossamerCapture
import GossamerCore
import SwiftUI
import simd

/// Shows a camera straight from the system, without its frames passing through the app.
struct CameraPreview: UIViewRepresentable
{
    let layers: [CALayer]

    func makeUIView(context: Context) -> Host
    {
        let host = Host()
        host.shown = layers
        return host
    }
    func updateUIView(_ host: Host, context: Context) {}
}
