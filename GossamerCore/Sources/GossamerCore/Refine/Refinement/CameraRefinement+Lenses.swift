import Foundation
import simd

extension CameraRefinement
{
    /// Photos not placed yet get what the others of their lens have in common. Those of unknown lenses get a focal length
    /// that is off from the guess as much as the known ones are.
    func updateTemplates()
    {
        let ratios = (0..<layout.lensCount).compactMap(updateTemplates(ofLens:))
        let ratio = ratios.reduce(.zero, +) / Float(max(ratios.count, 1))
        for photo in templates.indices where !isKnown[layout.lensOf[photo]]
        {
            templates[photo].focal = layout.shots[photo].guess.focal * ratio
        }
        for lens in 0..<layout.lensCount where layout.isFisheye[lens]
        {
            updateUnplacedFisheyes(ofLens: lens)
        }
    }

    /// Returns by how much the focal length is off from the guess, if that was found out.
    private func updateTemplates(ofLens lens: Int) -> SIMD2<Float>?
    {
        let photos = layout.photos(ofLens: lens)
        let focals = photos.compactMap { cameras[$0]?.focal }
        isKnown[lens] = !focals.isEmpty || layout.isExact[lens]
        guard let first = photos.first, !focals.isEmpty, !layout.isExact[lens] else
        {
            return nil
        }
        let focal = focals.reduce(.zero, +) / Float(focals.count)
        let center = photos.compactMap { cameras[$0]?.center }.reduce(.zero, +) / Float(focals.count)
        for photo in photos
        {
            templates[photo].focal = focal
            templates[photo].center = cameras[photo]?.center ?? center
        }
        return focal / layout.shots[first].guess.focal
    }

    /// Fisheye photos yet to be placed get the lens the others have.
    private func updateUnplacedFisheyes(ofLens lens: Int)
    {
        let groups = layout.members.indices.filter { layout.lensOf[layout.members[$0][0]] == lens }
        let placed = groups.filter { cameras[layout.members[$0][0]] != nil }
        guard let first = placed.first, var usual = fisheyes[first] else
        {
            return
        }
        usual.center = placed.map { fisheyes[$0]!.center }.reduce(.zero, +) / Float(placed.count)
        for group in groups where cameras[layout.members[group][0]] == nil
        {
            fisheyes[group] = usual
        }
    }

    /// Placed cameras take over the focal length of their templates.
    func applyTemplateFocals()
    {
        for photo in cameras.indices where cameras[photo] != nil
        {
            cameras[photo]!.focal = templates[photo].focal
        }
    }

    /// Tries a few lenses on some pairs, for a wrong guess loses the matches near the edges, which show the distortion best.
    func guessLenses() throws
    {
        for lens in 0..<layout.lensCount where !layout.isExact[lens]
        {
            try guessDistortion(ofLens: lens)
        }
        for lens in 0..<layout.lensCount where layout.isFisheye[lens]
        {
            try guessFisheyeFocal(ofLens: lens)
        }
        try straighten()
    }

    private func guessDistortion(ofLens lens: Int) throws
    {
        guard let tried = pairsToTry(ofLens: lens, limit: 60) else
        {
            return
        }
        let cameras = cameras
        let counts = try [Float(0), -0.3, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2].map { k1 in
            let distortion = Distortion(k1: k1)
            return (value: k1, kept: try countAgreeing(tried) { position, photo in distortion.straightened(position, cameras[photo]!) })
        }
        let best = counts.max { $0.kept < $1.kept }!
        log.append("matches kept per k1: " + counts.map { "\($0.value): \($0.kept)" }.joined(separator: ", "))
        if best.kept * 20 > counts[0].kept * 21
        {
            distortions[lens].k1 = best.value
        }
    }

    /// How much the lens shows is only a guess too.
    private func guessFisheyeFocal(ofLens lens: Int) throws
    {
        guard let tried = pairsToTry(ofLens: lens, limit: 80) else
        {
            return
        }
        let layout = layout
        let fisheyes = fisheyes
        let counts = try [Float(1), 0.65, 0.72, 0.8, 0.9, 1.1, 1.22, 1.35].map { zoom in
            let kept = try countAgreeing(tried) { position, photo in
                var zoomed = fisheyes[layout.groupOf[photo]]!
                zoomed.focal *= zoom
                return layout.flatPosition(position, photo, zoomed)
            }
            return (value: zoom, kept: kept)
        }
        let best = counts.max { $0.kept < $1.kept }!
        log.append("matches kept per fisheye focal length: " + counts.map { "\($0.value): \($0.kept)" }.joined(separator: ", "))
        if best.kept * 50 > counts[0].kept * 51
        {
            for group in fisheyes.indices where layout.lensOf[layout.members[group][0]] == lens
            {
                self.fisheyes[group]!.focal *= best.value
            }
        }
    }

    /// The placed pairs of a lens with the most candidates, or nil if there are too few to tell.
    private func pairsToTry(ofLens lens: Int, limit: Int) -> [Int]?
    {
        let own = pairs.indices.filter { layout.lensOf[pairs[$0].0] == lens && layout.lensOf[pairs[$0].1] == lens && isPlaced(pairs[$0]) }
        let largest = own.sorted { candidates[$0].count > candidates[$1].count }.prefix(limit)
        return largest.count < 5 ? nil : Array(largest)
    }

    /// How many candidates of the pairs fit their cameras, if `straighten` tells where they are without distortion.
    private func countAgreeing(_ tried: [Int], _ straighten: @Sendable (SIMD2<Float>, Int) -> SIMD2<Float>) throws -> Int
    {
        let cameras = cameras
        let features = features
        let pairs = pairs
        let candidates = candidates
        return try concurrentMap(tried.count) { index in
            let pair = tried[index]
            let (first, second) = pairs[pair]
            return PairGeometry.inliers(
                candidates[pair].map { straighten(features[first].positions[$0.a], first) },
                candidates[pair].map { straighten(features[second].positions[$0.b], second) },
                from: cameras[first]!, to: cameras[second]!
            ).count
        }.reduce(0, +)
    }

    /// Correcting less than half a pixel would only blur the photos.
    func dropSmallDistortions() throws
    {
        for lens in 0..<layout.lensCount where isKnown[lens] && !layout.isFisheye[lens]
        {
            let shift = distortions[lens].largestShift(templates[layout.lensOf.firstIndex(of: lens)!])
            log.append(String(format: "lens %d bends by up to %.1f px", lens, shift))
            if shift < 0.5
            {
                distortions[lens] = Distortion()
                canBend[lens] = false
            }
        }
        try straighten()
    }
}
