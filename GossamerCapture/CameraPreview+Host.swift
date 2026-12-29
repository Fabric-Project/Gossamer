import AVFoundation
import GossamerCapture
import GossamerCore
import SwiftUI
import simd

extension CameraPreview
{
    final class Host: UIView
    {
        var shown: [CALayer] = []
        {
            didSet
            {
                oldValue.forEach { $0.removeFromSuperlayer() }
                shown.forEach(layer.addSublayer)
            }
        }
        override func layoutSubviews()
        {
            super.layoutSubviews()
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            shown.forEach { $0.frame = bounds }
            CATransaction.commit()
        }
    }
}
