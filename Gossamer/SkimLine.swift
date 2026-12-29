import AVFoundation
import GossamerCore
import SwiftUI

struct SkimLine: View
{
    let skimmer: Skimmer
    let height: Double
    let x: (Double) -> Double

    var body: some View
    {
        if let place = skimmer.place
        {
            Rectangle().fill(.red).frame(width: 1, height: height).offset(x: x(place.moment)).allowsHitTesting(false)
        }
    }
}
