import AVFoundation
import GossamerCore
import SwiftUI

/// A frame of a movie, or what a splat looks like
struct FilePicture: View
{
    let file: CaptureModel.Saved
    var side: CGFloat = 64
    @State private var image: CGImage?

    var body: some View
    {
        Color.secondary.opacity(0.15)
            .overlay {
                if let image
                {
                    Image(decorative: image, scale: 1).resizable().scaledToFill()
                }
                else
                {
                    Image(systemName: file.isSplat ? "cube.transparent" : "film").foregroundStyle(.secondary)
                }
            }
            .frame(width: side, height: side).clipShape(.rect(cornerRadius: 8)).accessibilityHidden(true)
            .task(id: file.url) { image = await SmallPictures.picture(of: file.url, "list") { await Self.read(file) } }
    }

    private static func read(_ file: CaptureModel.Saved) async -> CGImage?
    {
        guard file.isSplat else
        {
            return await frame(of: file.url)
        }
        if let picture = UIImage(contentsOfFile: CaptureModel.picture(of: file.url).path)?.cgImage
        {
            return picture
        }
        return await frame(of: file.url.deletingPathExtension().appendingPathExtension("mov")) // Splats of older versions have no picture.
    }

    /// From the middle, as takes often start and end with a look at the floor
    private static func frame(of movie: URL) async -> CGImage?
    {
        let asset = AVURLAsset(url: movie)
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: 256, height: 256)
        guard let length = try? await asset.load(.duration) else
        {
            return nil
        }
        return try? await generator.image(at: CMTimeMultiplyByFloat64(length, multiplier: 0.5)).image
    }
}
