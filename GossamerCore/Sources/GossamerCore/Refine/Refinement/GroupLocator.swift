import Foundation
import simd

/// Finds where a group of photos was taken from the points that placed photos agree on.
struct GroupLocator: Sendable
{
    let layout: PhotoLayout
    let pairs: [(Int, Int)]
    let candidates: [[FeatureMatcher.Match]]
    let startCameras: [Camera?]
    let cameras: [Camera?]
    let templates: [Camera]
    let isKnown: [Bool]
    let positions: [[SIMD2<Float>]]
    /// Per photo and feature, its point if there is one
    let points: [[SIMD3<Float>?]]
    /// What the phone knows of how it was turned
    let guide: TurnGuide

    /// Nil if unknown, or clearly right already.
    func locate(_ group: Int) -> LocatedGroup?
    {
        let photos = layout.members[group]
        let views = photos.map(view)
        // No other place can win against a camera that already explains most of the matches.
        let current = cameras[photos[0]].map { agreeing(views, $0, limit: 12) }
        if let current, Self.count(current) * 2 > views.map(\.points.count).reduce(0, +)
        {
            return nil
        }
        guard let found = bestCamera(views), CameraRefiner.turnedAway(photos[0], found.camera, startCameras, cameras) < 45 else
        {
            return nil
        }
        // A detail matched in many photos is still only one piece of evidence.
        let details = zip(views, found.inliers).map { view, inliers in Set(inliers.map { view.details[$0] }).count }.reduce(0, +)
        let kept = current.map { zip($0, found.inliers).map { Set($0).intersection($1).count }.reduce(0, +) } ?? 0
        return LocatedGroup(camera: found.camera, details: details, moved: kept * 2 < Self.count(found.inliers))
    }

    private static func count(_ inliers: [[Int]]) -> Int
    {
        inliers.map(\.count).reduce(0, +)
    }

    private func view(_ photo: Int) -> PlacementView
    {
        var view = PlacementView(photo: photo)
        for (index, pair) in pairs.enumerated() where pair.0 == photo || pair.1 == photo
        {
            let isFirst = pair.0 == photo
            let other = isFirst ? pair.1 : pair.0
            for match in candidates[index]
            {
                let (own, theirs) = isFirst ? (match.a, match.b) : (match.b, match.a)
                if let point = points[other][theirs]
                {
                    view.points.append(point)
                    view.positions.append(positions[photo][own])
                    view.details.append(own)
                }
            }
        }
        return view
    }

    /// Per view, the matches that `camera`, that of the first photo, explains.
    private func agreeing(_ views: [PlacementView], _ camera: Camera, limit: Float) -> [[Int]]
    {
        views.map { view in
            let own = layout.camera(of: view.photo, from: views[0].photo, camera)
            return view.points.indices.filter { CameraRefiner.error(own, view.points[$0], view.positions[$0]) < limit }
        }
    }

    /// The camera of the first photo that most matches agree with, going by each photo in turn.
    private func bestCamera(_ views: [PlacementView]) -> (camera: Camera, inliers: [[Int]])?
    {
        var best: (camera: Camera, inliers: [[Int]])?
        for view in views
        {
            guard let placed = placeByPhone(view) else
            {
                continue
            }
            let camera = layout.camera(of: views[0].photo, from: view.photo, placed.camera)
            let inliers = views.count == 1 ? [placed.inliers] : agreeing(views, camera, limit: 4)
            if Self.count(inliers) > best.map({ Self.count($0.inliers) }) ?? 0
            {
                best = (camera, inliers)
            }
        }
        return best
    }

    /// Things can look alike elsewhere too, but the phone knows which way it was turned.
    private func placeByPhone(_ view: PlacementView) -> (camera: Camera, inliers: [Int])?
    {
        let found = place(view)
        if let found, guide.error(of: view.photo, found.camera) ?? 0 <= 15
        {
            return found
        }
        guard isKnown[layout.lensOf[view.photo]], let turn = guide.turn(of: view.photo) else
        {
            return nil
        }
        return CameraPlacement.place(templates[view.photo], turned: turn, points: view.points, positions: view.positions)
    }

    private func place(_ view: PlacementView) -> (camera: Camera, inliers: [Int])?
    {
        let template = templates[view.photo]
        var best = CameraPlacement.place(template, points: view.points, positions: view.positions)
        guard !isKnown[layout.lensOf[view.photo]] else
        {
            return best
        }
        // The focal length is a guess, so try others.
        for step in [-4, -3, -2, -1, 1, 2, 3, 4]
        {
            var other = template
            other.focal *= exp2(Float(step) / 4)
            let result = CameraPlacement.place(other, points: view.points, positions: view.positions)
            if let result, result.inliers.count > best?.inliers.count ?? 0
            {
                best = result
            }
        }
        return best
    }
}
