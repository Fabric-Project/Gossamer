import SwiftUI

/// Makes the pictures of all phones brighter or darker, and gives focus back to the cameras.
struct ExposureBar: View
{
    @ObservedObject var model: CaptureModel
    let bias: Float

    var body: some View
    {
        HStack(spacing: 12) {
            Image(systemName: "sun.max")
            Slider(value: Binding(get: { bias }, set: { model.expose(bias: ($0 * 10).rounded() / 10) }), in: -3...3) {
                Text("Exposure")
            } onEditingChanged: { isEditing in
                if !isEditing
                {
                    model.shareAim()
                }
            }
            .accessibilityValue(text)
            Text(text).font(.caption.monospacedDigit()).frame(width: 52, alignment: .trailing)
            Button("Auto", action: model.stopAiming).font(.callout.bold())
                .accessibilityHint("Lets focus and exposure follow the scene again")
        }
        .tint(.yellow)
    }

    private var text: String { String(format: "%+.1f EV", bias == 0 ? 0 : bias) }
}
