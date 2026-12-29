import AVFoundation
import GossamerCapture
import GossamerCore
import SwiftUI
import simd

struct RecordButton: View
{
    @ObservedObject var model: CaptureModel

    private var isRecording: Bool { if case .recording = model.activity { true } else { false } }

    var body: some View
    {
        Button(action: model.press) {
            ZStack {
                Circle().stroke(.white, lineWidth: 4).frame(width: 72, height: 72)
                RoundedRectangle(cornerRadius: isRecording ? 6 : 30).fill(.red).frame(
                    width: isRecording ? 30 : 60, height: isRecording ? 30 : 60)
            }
        }
        .disabled(!isRecording && !model.canRecord)
        .opacity(isRecording || model.canRecord ? 1 : 0.4)
        .accessibilityLabel(isRecording ? "Stop" : "Record")
        .animation(.easeOut(duration: 0.2), value: isRecording)
    }
}
