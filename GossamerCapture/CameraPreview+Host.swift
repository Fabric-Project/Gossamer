import AVFoundation
import GossamerCapture
import GossamerCore
import SwiftUI
import simd

extension CameraPreview
{
    final class Host: UIView
    {
        var shown: CALayer?
        {
            didSet
            {
                oldValue?.removeFromSuperlayer()
                if let shown
                {
                    layer.addSublayer(shown)
                }
            }
        }
        override func layoutSubviews()
        {
            super.layoutSubviews()
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            shown?.frame = bounds
            CATransaction.commit()
        }
    }
}
