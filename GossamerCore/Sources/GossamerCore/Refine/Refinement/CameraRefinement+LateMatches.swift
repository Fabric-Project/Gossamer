extension CameraRefinement
{
    /// Matches of pairs that the first solve has no use for, because a photo of them has no camera yet. They are found meanwhile.
    struct LateMatches
    {
        let pairs: [Int]
        let matcher: FeatureMatcher
        let job: BackgroundJob<[[FeatureMatcher.Match]]>
    }
}
