import GossamerCore
import SwiftUI

/// A row of the timeline: what it shows at the pointer, which lens that is of, and what became of it
struct TrackName: View
{
    let session: Session, row: MovieFrames
    let height: Double, shape: Double
    /// Of the widest picture in any row, so that all texts begin below each other
    let pictureWidth: Double
    /// Rows of one movie share its name, which the first one shows.
    let showsFile: Bool

    private static let widest = 104.0

    static func width(_ height: Double, _ shape: Double) -> Double
    {
        min(height * shape, widest)
    }

    private var photo: PhotoInfo? { session.photos.indices.contains(row.movie) ? session.photos[row.movie] : nil }
    private var status: PhotoStatus { row.isDepth ? .waiting : session.status(row.movie) }
    private var isSelected: Bool { session.selection == row.movie && !row.isDepth }
    private var title: String? { row.isDepth ? "LiDAR" : photo?.lensName?.title }

    var body: some View
    {
        Button {
            session.select(row.movie)
        } label: {
            HStack(spacing: 8) {
                picture.frame(width: pictureWidth)
                texts.frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(height: height)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Movie \(row.movie + 1)" + (row.isDepth ? ", LiDAR depth" : "")).accessibilityValue(status.title)
        .help(help)
    }

    private var picture: some View
    {
        let width = Self.width(height, shape)
        let outline = isSelected ? Color.blue : status.symbol != nil ? status.color : .white.opacity(0.15)
        return CurrentFrame(frames: row)
            .frame(width: width, height: width / shape)
            .clipShape(RoundedRectangle(cornerRadius: 5))
            .overlay(alignment: .topTrailing) {
                if let symbol = status.symbol
                {
                    Image(systemName: symbol).symbolRenderingMode(.palette).foregroundStyle(.white, status.color).font(.system(size: 13))
                        .padding(4).shadow(radius: 1)
                }
            }
            .overlay { RoundedRectangle(cornerRadius: 5).strokeBorder(outline, lineWidth: isSelected ? 3 : 1) }
    }

    private var texts: some View
    {
        VStack(alignment: .leading, spacing: 2) {
            if let title
            {
                Text(title).font(.caption.weight(.semibold))
            }
            if showsFile, let photo
            {
                (Text(photo.capture == nil ? "" : "\(Image(systemName: CaptureLabel.symbol)) ") + Text(session.name(of: photo)))
                    .font(.caption2).foregroundStyle(.secondary).lineLimit(3).truncationMode(.middle)
            }
        }
        .multilineTextAlignment(.leading)
    }

    private var help: String
    {
        if row.isDepth
        {
            return "How far LiDAR says things are: red is near, blue is 5 meters away, black is unknown"
        }
        let path = session.movies?.movies[row.movie].path ?? ""
        return status.title.isEmpty ? path : "\(path)\n\(status.title)"
    }
}
