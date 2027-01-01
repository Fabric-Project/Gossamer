import SwiftUI

/// Shows where someone tapped to focus. Pale until the cameras have settled.
struct FocusMark: View
{
    let place: CGPoint
    let isAiming: Bool

    var body: some View
    {
        RoundedRectangle(cornerRadius: 4).strokeBorder(.yellow, lineWidth: 1.5)
            .frame(width: 76, height: 76)
            .scaleEffect(isAiming ? 1.2 : 1)
            .opacity(isAiming ? 0.5 : 1)
            .animation(.easeOut(duration: 0.2), value: isAiming)
            .position(place)
            .ignoresSafeArea()
            .allowsHitTesting(false)
            .accessibilityHidden(true)
    }
}
