import SwiftUI

/// The stages of a splat, marked by what became of them. The first one leads back to the photos and settings.
struct StageTrail: View
{
    let session: Session
    /// Then only the current stage has room for its name.
    let isNarrow: Bool

    var body: some View
    {
        HStack(spacing: 5) {
            ForEach(Stage.allCases, id: \.self) { stage in
                if stage != .media
                {
                    Image(systemName: "chevron.compact.right").foregroundStyle(.tertiary).accessibilityHidden(true)
                }
                if stage == .media, session.stage != .media
                {
                    Button { session.returnToMedia() } label: { label(stage) }.buttonStyle(.plain)
                        .disabled(session.isExporting || session.isRefining || session.isOpening).help("Back to the photos and settings")
                }
                else
                {
                    label(stage).help(stage.title)
                }
            }
        }
        .font(.callout).lineLimit(1).fixedSize().padding(.horizontal, 6)
    }

    private func label(_ stage: Stage) -> some View
    {
        let mark = session.mark(of: stage)
        let isCurrent = stage == session.stage
        return HStack(spacing: 3) {
            if let symbol = mark.symbol
            {
                Image(systemName: symbol).font(.caption2).foregroundStyle(mark.color)
            }
            if !isNarrow || isCurrent
            {
                Text(stage.title).fontWeight(isCurrent ? .semibold : .regular).foregroundStyle(isCurrent ? .primary : .secondary)
            }
            else if mark.symbol == nil
            {
                Image(systemName: "circle").font(.caption2).foregroundStyle(.tertiary)
            }
        }
        .contentShape(Rectangle())
        .accessibilityElement(children: .ignore).accessibilityLabel(stage.title).accessibilityValue(mark.title)
    }
}
