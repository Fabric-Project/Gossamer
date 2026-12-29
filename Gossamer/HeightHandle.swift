import SwiftUI

/// The line above something that sticks to the bottom. Dragging it changes how high that is.
struct HeightHandle: View
{
    @Binding var height: Double
    let range: ClosedRange<Double>
    @State private var before: Double?

    var body: some View
    {
        Divider()
            .overlay {
                Color.clear.frame(height: 9).contentShape(Rectangle())
                    .onHover { $0 ? NSCursor.resizeUpDown.push() : NSCursor.pop() }
                    .gesture(drag)
            }
            .zIndex(1)
    }

    private var drag: some Gesture
    {
        DragGesture(minimumDistance: 1, coordinateSpace: .global).onChanged { drag in
            let from = before ?? height
            before = from
            height = min(max(from - drag.translation.height, range.lowerBound), range.upperBound)
        }.onEnded { _ in before = nil }
    }
}
