extension CameraFinder
{
    /// A result that may turn out not to be the best
    struct Attempt
    {
        var found: Reconstruction
        var timings: [(part: String, seconds: Double)]
        var log: [String]
    }
}
