import GossamerCore
import SwiftUI

/// What has to be known to read photos and movies for a splat that stands still
struct ImportOptions: View
{
    @Binding var lens: LensKind
    @Binding var frames: Int?
    let hasMovies: Bool
    /// For a narrow place, where the explanations wait behind the info buttons
    var isShort = false
    var isDisabled = false

    var body: some View
    {
        MenuSetting(
            isShort ? "Lens" : "Image Type / Lens", $lens, LensKind.allCases, isShort ? "" : lens.note,
            "What took the pictures. Automatic reads the file, then looks at the picture. Choose Fisheye yourself for action cameras, which it can't always tell. Gossamer then works out exactly how the lens bends things.",
            isSpread: isShort, isDisabled: isDisabled
        ) { $0.title }
        if hasMovies
        {
            if !isShort
            {
                Divider()
            }
            MenuSetting(
                isShort ? "Frames" : "Movie Frames", $frames, [nil, 100, 200, 400] as [Int?],
                isShort ? "" : frames.map { "Aims for \($0) sharp frames per movie." } ?? "Goes by how far the camera moves.",
                "How many frames to take of each movie, the sharpest ones, evenly along the camera's way. More can fill gaps, but finding the cameras takes longer. A short or still movie may give fewer. A 360° frame becomes six pictures, so there are 200 at most.",
                isSpread: isShort, isDisabled: isDisabled
            ) { $0.map { "\($0)" } ?? "Auto" }
        }
    }
}
