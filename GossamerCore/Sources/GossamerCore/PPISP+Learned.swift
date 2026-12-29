extension PPISP
{
    /// All parameters, to go on with them later
    struct Learned: Codable, Sendable
    {
        let photos, lenses, usualLens: Int
        let parameters: [Double]

        var isWhole: Bool
        {
            photos >= 0 && lenses > 0 && 0..<lenses ~= usualLens && parameters.allSatisfy(\.isFinite)
                && parameters.count == photos * PPISP.photoCount + lenses * PPISP.lensCount
        }
    }
}
