import AppKit
import SwiftUI

extension Color
{
    /// Behind photos and movies. Darker than the window, so that they stand out.
    static let mediaBackground = Color(
        nsColor: NSColor(name: nil) { appearance in
            NSColor(white: appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua ? 0.055 : 0.78, alpha: 1)
        })
}
