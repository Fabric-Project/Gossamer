import GossamerCore
import SwiftUI

/// One kind of splat to choose, or why it can't be.
struct KindCard: View
{
    let draft: ImportDraft, kind: SplatKind

    var body: some View
    {
        let obstacle = draft.obstacle(to: kind)
        let isChosen = draft.kind == kind && obstacle == nil
        Button {
            draft.chosenKind = kind
        } label: {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Image(systemName: kind.symbol).foregroundStyle(isChosen ? .blue : .secondary)
                    Text(kind.title).font(.headline)
                    Text(kind.short).font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    Image(systemName: isChosen ? "checkmark.circle.fill" : "circle").foregroundStyle(isChosen ? .blue : .secondary)
                }
                Text(obstacle ?? kind.explanation).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    .multilineTextAlignment(.leading)
            }
            .padding(12)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .background(isChosen ? Color.blue.opacity(0.1) : Color.secondary.opacity(0.07), in: RoundedRectangle(cornerRadius: 10))
            .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(isChosen ? .blue : .clear, lineWidth: 2) }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain).disabled(obstacle != nil).opacity(obstacle == nil ? 1 : 0.55)
        .accessibilityAddTraits(isChosen ? .isSelected : [])
    }
}
