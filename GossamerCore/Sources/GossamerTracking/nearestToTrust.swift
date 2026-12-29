/// From how many meters on a LiDAR picture is right. The iPhone 14 Pro's says 0.7 m or more, whatever is closer. The iPhone 17 Pro's was right from 0.15 m on, so
/// a picture that has nearer things in it comes from a LiDAR that sees them.
public func nearestToTrust(_ meters: [Float]) -> Float
{
    meters.count { $0 < 0.6 } * 100 > meters.count ? 0 : 0.72
}
