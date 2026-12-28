import GossamerCore
import SwiftUI
import simd

struct Scrubber: View
{
    let length: Double
    let viewport: Viewport
    let moment: Double
    /// Where the pointer holds it
    @State private var held: Double?

    var body: some View
    {
        Slider(
            value: Binding(
                get: { held ?? moment },
                set: {
                    held = $0
                    viewport.seek($0)
                }), in: 0...length
        ) { isHeld in if !isHeld { held = nil } }
        .labelsHidden().accessibilityLabel("Moment")
    }
}
