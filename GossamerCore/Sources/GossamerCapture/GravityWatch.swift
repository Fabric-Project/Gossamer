#if os(iOS)
    import CoreMotion
    import GossamerCore

    /// Follows how the phone is held, even while its screen is locked upright.
    final class GravityWatch
    {
        private let motion = CMMotionManager(), queue = OperationQueue(), held = Locked(HeldTurn())

        init()
        {
            motion.accelerometerUpdateInterval = 0.1
            motion.startAccelerometerUpdates(to: queue) { [held] data, _ in
                if let gravity = data?.acceleration
                {
                    held.withLock { $0.feel(x: gravity.x, y: gravity.y) }
                }
            }
        }

        deinit
        {
            motion.stopAccelerometerUpdates()
        }

        var quarterTurns: Int { held.withLock { $0.quarters } }
    }
#endif
