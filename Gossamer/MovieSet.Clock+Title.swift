import GossamerCore

extension MovieSet.Clock
{
    /// As the choices for the synchronization are called
    var title: String
    {
        switch self
        {
        case .timecode: "Timecode"
        case .sound: "Sound"
        case .firstFrames: "None"
        }
    }
}
