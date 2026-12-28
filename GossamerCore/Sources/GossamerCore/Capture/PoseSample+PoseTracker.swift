import CoreVideo
import GossamerTracking
import simd

extension PoseSample
{
    /// The same way in meters, where LiDAR tells how large a unit is. Along the way, the tracker's unit slowly changes, for it only knows it from the corners it
    /// follows, and those change. So each step gets the size that LiDAR saw at that time.
    public static func even(_ samples: [PoseSample]) -> [PoseSample]
    {
        var result = samples
        for (_, own) in Dictionary(grouping: samples.indices, by: { samples[$0].stretch }) where samples[own.last!].perMeter > 0
        {
            let first = samples[own.first { samples[$0].perMeter > 0 }!].perMeter
            var ahead = own.startIndex
            var unit = first
            var place = SIMD3<Float>.zero
            for (k, i) in own.enumerated()
            {
                // LiDAR's word is about the last seconds, so the one from a bit later is the best.
                while ahead + 1 < own.count, samples[own[ahead]].time < samples[i].time + 1.5
                {
                    ahead += 1
                }
                if samples[own[ahead]].perMeter > 0
                {
                    unit = samples[own[ahead]].perMeter
                }
                if k > 0
                {
                    place += (samples[i].place - samples[own[k - 1]].place) / unit
                }
                result[i].place = place
                result[i].distance = samples[i].distance / unit
                result[i].perMeter = 1
            }
        }
        return result
    }
}
