import Combine
import CoreGraphics
import GossamerCore

/// What changes with every frame. Apart from `CaptureModel`, so that only the views that show it are drawn again.
@MainActor final class LiveSight: ObservableObject
{
    /// What LiDAR sees, while it is asked for
    @Published var depth: CGImage?
    /// Where the phone was during this take, every tenth of a second or so
    @Published private(set) var way: [PoseSample] = []
    /// Where it is
    @Published private(set) var pose: PoseSample?

    func moved(_ pose: PoseSample)
    {
        if pose.stretch != self.pose?.stretch
        {
            way = []
        }
        if way.last.map({ pose.time - $0.time > 0.1 }) ?? true
        {
            way.append(pose)
        }
        self.pose = pose
    }

    func forgetWay()
    {
        way = []
        pose = nil
    }
}
