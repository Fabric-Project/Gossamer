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
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 12) {
                    Image(systemName: kind.symbol).font(.system(size: 32)).foregroundStyle(isChosen ? .blue : .secondary)
                        .frame(width: 42, height: 42)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(kind.title).font(.title2.weight(.semibold))
                        Text(kind.subtitle).font(.title3).foregroundStyle(.secondary)
                    }
                    Spacer()
                    Image(systemName: isChosen ? "checkmark.circle.fill" : "circle").font(.title3)
                        .foregroundStyle(isChosen ? .blue : .secondary).frame(maxHeight: .infinity, alignment: .top)
                }
                .fixedSize(horizontal: false, vertical: true)
                Text(obstacle ?? kind.explanation).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    .multilineTextAlignment(.leading)
            }
            .padding(16)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .background(isChosen ? Color.blue.opacity(0.1) : Color.secondary.opacity(0.07), in: RoundedRectangle(cornerRadius: 10))
            .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(isChosen ? .blue : .clear, lineWidth: 2) }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain).disabled(obstacle != nil).opacity(obstacle == nil ? 1 : 0.55)
        .accessibilityAddTraits(isChosen ? .isSelected : [])
    }
}
