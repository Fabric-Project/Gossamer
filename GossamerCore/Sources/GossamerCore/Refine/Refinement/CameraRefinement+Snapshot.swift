extension CameraRefinement
{
    /// Everything that placing photos changes, to go back to.
    struct Snapshot
    {
        let cameras: [Camera?]
        let templates: [Camera]
        let distortions: [Distortion]
        let isKnown: [Bool]
        let fisheyes: [Fisheye?]
        let idealPositions: [[SIMD2<Float>]]
        let matches: [[FeatureMatcher.Match]?]
        let tracks: [Track]
    }

    func snapshot() -> Snapshot
    {
        Snapshot(
            cameras: cameras, templates: templates, distortions: distortions, isKnown: isKnown, fisheyes: fisheyes,
            idealPositions: idealPositions, matches: matches, tracks: tracks)
    }

    func restore(_ snapshot: Snapshot)
    {
        cameras = snapshot.cameras
        templates = snapshot.templates
        distortions = snapshot.distortions
        isKnown = snapshot.isKnown
        fisheyes = snapshot.fisheyes
        idealPositions = snapshot.idealPositions
        matches = snapshot.matches
        tracks = snapshot.tracks
    }
}
