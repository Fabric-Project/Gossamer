import Foundation
import simd

/// Cameras that were worked out before, by Gossamer or another tool, as a folder tells them. Nothing here depends on the photos yet;
/// `fit` finds out which photo is whose.
public struct KnownCameras: Sendable
{
    public let folder: URL
    public let shots: [Shot]
    /// What only Gossamer writes: where the photos are, and what they were used for. Nil for other tools.
    public let saved: SavedCameras?
    let points: [Point]
    /// How many cameras the folder's other solves have, if there are any. COLMAP writes one for each group of photos it can't join.
    public internal(set) var others: [Int] = []

    /// Who worked them out
    public var tool: String { saved == nil ? "COLMAP" : "Gossamer" }

    /// The folder's name, or that of the scene if COLMAP only numbered it, as in truck/sparse/0
    public var name: String
    {
        folder.pathComponents.last { $0 != "sparse" && Int($0) == nil } ?? folder.lastPathComponent
    }

    /// Reads a folder with COLMAP's files, as binary or text.
    public init(_ folder: URL) throws
    {
        self.folder = folder
        let model = try ColmapModel(folder)
        guard !model.images.isEmpty else
        {
            throw GossamerError.scene("\(folder.lastPathComponent) has no cameras in it")
        }
        saved = try SavedCameras.read(from: folder)
        points = model.points.values.map { Point(position: $0.position, color: $0.color) }
        shots = try model.images.map { image in
            guard let lens = model.lenses[image.lensID] else
            {
                throw GossamerError.scene("\(folder.lastPathComponent): \(image.name) has no lens")
            }
            return Shot(
                name: image.name, rotation: image.rotation, translation: image.translation, lens: lens, seen: image.observations.count,
                error: image.medianError(lens, model.points))
        }
    }
}
