import SwiftUI

/// Says why there is nothing to see. Like `ContentUnavailableView`, which needs iOS 17.
struct EmptyNote: View
{
    let title: String
    let symbol: String
    let reason: String

    var body: some View
    {
        VStack(spacing: 8) {
            Image(systemName: symbol).font(.system(size: 48)).foregroundStyle(.secondary).accessibilityHidden(true)
            Text(title).font(.title2.bold())
            Text(reason).font(.callout).foregroundStyle(.secondary).multilineTextAlignment(.center)
        }
        .padding(32)
    }
}
