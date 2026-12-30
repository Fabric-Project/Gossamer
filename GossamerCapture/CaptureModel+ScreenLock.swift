import UIKit

extension CaptureModel
{
    /// The cameras are up, or there is work that locking would stop. Setting up many phones takes a while, and unlocking each of
    /// them to check its framing is a nuisance.
    private var keepsScreenOn: Bool { !showsCameraRoll || isBusy || isMakingSplat || sending }

    /// The only place that decides whether the phone may dim and lock by itself.
    func updateScreenLock()
    {
        UIApplication.shared.isIdleTimerDisabled = keepsScreenOn
    }
}
