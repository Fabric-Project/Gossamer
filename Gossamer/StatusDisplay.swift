import SwiftUI

/// What goes on right now, in the middle of the toolbar: in words, as bars, and how far it is along the bottom.
struct StatusDisplay: View
{
    let session: Session
    let isNarrow: Bool

    var body: some View
    {
        let status = session.status
        let levels = session.levels
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 0) {
                Text(status.title).font(.callout.weight(.medium))
                if !status.detail.isEmpty
                {
                    Text(status.detail).font(.caption).foregroundStyle(.secondary).monospacedDigit()
                }
            }
            .lineLimit(1).truncationMode(.tail)
            Spacer(minLength: 0)
            if !levels.isEmpty
            {
                LevelBars(levels: levels).frame(width: isNarrow ? 64 : 128, height: 22).opacity(session.isPaused ? 0.5 : 1)
                    .accessibilityHidden(true)
            }
            else if status.isBusy, status.fraction == nil
            {
                ProgressView().controlSize(.small)
            }
        }
        .padding(.horizontal, 10)
        .frame(width: isNarrow ? 250 : 380, height: 36)
        .overlay(alignment: .bottomLeading) {
            if let fraction = status.fraction
            {
                bar(fraction, isBusy: status.isBusy)
            }
        }
        .background(.quaternary.opacity(0.6))
        .clipShape(RoundedRectangle(cornerRadius: 7))
        .help(status.detail)
        .accessibilityElement(children: .ignore).accessibilityLabel(status.title).accessibilityValue(status.detail)
    }

    private func bar(_ fraction: Double, isBusy: Bool) -> some View
    {
        GeometryReader { area in
            Rectangle().fill(isBusy ? Color.accentColor : .secondary).frame(width: area.size.width * fraction)
        }
        .frame(height: 2)
    }
}
