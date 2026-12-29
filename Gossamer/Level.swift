import SwiftUI

/// One bar of `LevelBars`
struct Level
{
    /// From 0 to 1, or nil if it is not known yet
    var height: Double?
    var color = Color.accentColor
}
