import GossamerCapture
import SwiftUI

extension CaptureModel
{
    /// One of the settings, for a control that shows and changes it
    func setting<T>(_ key: WritableKeyPath<RigSettings, T>) -> Binding<T>
    {
        Binding(
            get: { self.settings[keyPath: key] },
            set: {
                var new = self.settings
                new[keyPath: key] = $0
                self.change(new)
            })
    }
}
