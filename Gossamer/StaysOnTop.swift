import SwiftUI

/// Keeps a row at the top of what scrolls below it.
struct StaysOnTop: ViewModifier
{
    func body(content: Content) -> some View
    {
        content.visualEffect { row, place in
            row.offset(y: max(-place.frame(in: .scrollView(axis: .vertical)).minY, 0))
        }
    }
}
