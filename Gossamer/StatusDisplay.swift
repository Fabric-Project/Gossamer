import SwiftUI

/// What goes on right now, in the middle of the toolbar: in words, as bars, and how far it is as a filled part.
struct StatusDisplay: View
{
    let session: Session
    let width: Double

    var body: some View
    {
        let status = session.status
        let tint = status.isBusy ? Color.blue : .secondary
        HStack(spacing: 10) {
            words(status)
            Spacer(minLength: 0)
            graphic(status)
            if let fraction = status.fraction
            {
                Text(fraction.formatted(.percent.precision(.fractionLength(0)))).font(.callout.weight(.semibold)).monospacedDigit()
                    .frame(minWidth: 36, alignment: .trailing)
            }
        }
        .padding(.horizontal, 10)
        .frame(width: width, height: 36)
        .background(alignment: .leading) {
            if let fraction = status.fraction
            {
                tint.opacity(0.22).frame(width: width * fraction)
            }
        }
        .overlay(alignment: .bottomLeading) {
            if let fraction = status.fraction
            {
                tint.frame(width: width * fraction, height: 3)
            }
        }
        .background(.quaternary.opacity(0.6))
        .clipShape(RoundedRectangle(cornerRadius: 7))
        .help(status.detail)
        .accessibilityElement(children: .ignore).accessibilityLabel(status.title).accessibilityValue(status.detail)
    }

    private func words(_ status: SessionStatus) -> some View
    {
        VStack(alignment: .leading, spacing: 0) {
            Text(status.title).font(.callout.weight(.semibold))
            if !status.detail.isEmpty
            {
                Text(status.detail).font(.caption).foregroundStyle(.secondary).monospacedDigit()
            }
        }
        .lineLimit(1).truncationMode(.tail)
    }

    @ViewBuilder private func graphic(_ status: SessionStatus) -> some View
    {
        let levels = session.levels
        if !levels.isEmpty
        {
            LevelBars(levels: levels).frame(width: width < 380 ? 64 : 128, height: 22).opacity(session.isPaused ? 0.5 : 1)
                .accessibilityHidden(true)
        }
        else if status.isBusy, status.fraction == nil
        {
            ProgressView().controlSize(.small)
        }
    }
}
