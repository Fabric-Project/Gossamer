extension FeatureMatcher
{
    struct Match: Sendable
    {
        /// Index of the feature in the first photo
        var a: Int
        /// Index of the feature in the second photo
        var b: Int
        /// Between the descriptors, in radians
        var angle: Float
    }
}

extension FeatureMatcher
{
}
