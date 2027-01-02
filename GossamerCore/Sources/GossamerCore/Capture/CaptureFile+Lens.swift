import CoreMedia
import simd

extension CaptureFile
{
    /// How much one of the phone's lenses shows, in pixels of its upright pictures, as the phone says. Without a `track`, of the first lens.
    /// Nil if it doesn't tell.
    func uprightLens(_ track: CMPersistentTrackID?) -> (number: Int, focal: SIMD2<Float>, width: Int, height: Int)?
    {
        guard let number = track.map({ videos.firstIndex(of: $0) }) ?? 0, number < info.lenses.count, let focal = info.lenses[number].focal else
        {
            return nil
        }
        let lens = info.lenses[number]
        let isTurned = quarterTurns % 2 == 1
        return isTurned ? (number, [focal.y, focal.x], lens.height, lens.width) : (number, focal, lens.width, lens.height)
    }
}
