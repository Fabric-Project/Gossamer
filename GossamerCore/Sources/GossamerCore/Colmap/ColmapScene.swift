import Foundation
import simd

/// Posed photos and sparse points in COLMAP's binary layout, split the way radiance field benchmarks do:
/// every 8th photo by name is held out for testing.
public struct ColmapScene: Sendable
{
    private static let holdOutInterval = 8

    public let train: [View]
    public let test: [View]
    public let points: [Point]
    /// 1.1 times the largest distance of a training camera from their mean. Position learning rates scale with it.
    public let radius: Float

    /// `sparse` is the folder with the .bin files, `sparse/0` in the scene's folder by default.
    public init(folder: URL, images: String, sparse: URL? = nil, holdOut: Bool = true) throws
    {
        let reader = ColmapSceneReader(folder: sparse ?? folder.appending(path: "sparse/0"))
        let views = try reader.readViews(imageFolder: folder.appending(path: images))
        guard views.count > 1 else
        {
            throw GossamerError.scene("\(folder.path): needs at least 2 posed photos")
        }

        let testIndices = holdOut ? Set(stride(from: 0, to: views.count, by: Self.holdOutInterval)) : []
        train = views.indices.filter { !testIndices.contains($0) }.map { views[$0] }
        test = views.indices.filter { testIndices.contains($0) }.map { views[$0] }
        points = try reader.readPoints()
        radius = Self.radius(of: train.map(\.camera))
    }

    static func radius(of cameras: [Camera]) -> Float
    {
        let centers = cameras.map { SIMD3<Double>($0.position) }
        let mean = centers.reduce(.zero, +) / Double(centers.count)
        return Float(1.1 * centers.map { simd_distance($0, mean) }.max()!)
    }

    /// Writes the three .bin files, with one camera per photo and without 2D observations.
    public static func write(views: [View], points: [Point], to folder: URL) throws
    {
        try ColmapSceneWriter(views: views, points: points).write(to: folder)
    }
}
