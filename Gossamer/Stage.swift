/// Where a splat is on its way, from the first photo to the end
enum Stage: Int, CaseIterable
{
    case media, cameras, training, splat

    var title: String
    {
        switch self
        {
        case .media: "Media"
        case .cameras: "Cameras"
        case .training: "Training"
        case .splat: "Splat"
        }
    }
}
