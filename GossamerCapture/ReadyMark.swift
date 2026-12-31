import GossamerCapture
import SwiftUI

/// A green check for a phone that a take could start on now, and a spinner while it gets there.
struct ReadyMark: View
{
    let status: RigStatus
    let aim: Aim?

    var body: some View
    {
        mark.frame(width: 14, height: 14).accessibilityHidden(true)
    }

    @ViewBuilder private var mark: some View
    {
        if status.isReady(for: aim)
        {
            Image(systemName: "checkmark.circle.fill").font(.system(size: 12)).foregroundStyle(.green)
        }
        else if status.activity == .ready || status.activity == .preparing
        {
            ProgressView().controlSize(.mini)
        }
        else
        {
            Image(systemName: status.activity == .recording ? "record.circle" : "circle.fill").font(.system(size: 8))
                .foregroundStyle(status.color)
        }
    }
}
