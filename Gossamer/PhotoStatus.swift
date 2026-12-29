import GossamerCore
import SwiftUI

/// What became of a photo.
enum PhotoStatus: Equatable
{
    /// Not known yet.
    case waiting
    case used
    /// Has a camera, but was kept out of training, to compare the splat with it.
    case heldOut
    /// Used, but it may harm the splat.
    case doubtful(Reconstruction.Doubt)
    case leftOut(LeftOut.Reason)

    var needsAttention: Bool
    {
        switch self
        {
        case .waiting, .used, .heldOut: false
        case .doubtful, .leftOut: true
        }
    }
}

extension PhotoStatus
{
    var symbol: String?
    {
        switch self
        {
        case .waiting: nil
        case .used: "checkmark.circle.fill"
        case .heldOut: "eye.slash.circle.fill"
        case .doubtful: "exclamationmark.triangle.fill"
        case .leftOut: "xmark.circle.fill"
        }
    }

    var color: Color
    {
        switch self
        {
        case .waiting: .secondary
        case .used: .green
        case .heldOut: .blue
        case .doubtful: .orange
        case .leftOut: .red
        }
    }

    var title: String
    {
        switch self
        {
        case .waiting: ""
        case .used: "Used"
        case .heldOut: "Held out: not trained on"
        case .doubtful(.fewPoints): "Used, but loosely placed"
        case .doubtful(.misplaced): "Used, but its camera seems wrong"
        case .doubtful(.exposure): "Used, but exposed differently"
        case .leftOut(.onlyMatchesLeftOut): "Left out: cut off from the rest"
        case .leftOut(.noMatches): "Left out: no overlap"
        case .leftOut(.unclear): "Left out: place unclear"
        case .leftOut(.notInFile): "Left out: no camera in the file"
        case .leftOut(.noDetail): "Left out: too little detail"
        }
    }

    var advice: String?
    {
        switch self
        {
        case .waiting, .used: nil
        case .heldOut: "The splat never learned from it, so it tells how good new views look. It still helped to place the cameras."
        case .doubtful(.fewPoints):
            "It shares little with the other photos, so its camera may be slightly off. More photos nearby would help."
        case .doubtful(.misplaced):
            "Its camera came from a file, but it shows something else than that camera would. It may have moved since. Choose Find Again to work out all cameras anew."
        case .doubtful(.exposure):
            "It is more than twice as bright or dark as the others. Gossamer evened that out, but some detail is lost. Lock the exposure when you can."
        case .leftOut(.onlyMatchesLeftOut):
            "It overlaps with a few photos, but those are cut off from the others too. Photos taken in between would connect them."
        case .leftOut(.noMatches): "No other photo shows enough of the same things. Take more photos nearby, with small steps in between."
        case .leftOut(.unclear):
            "It shares some details with the others, but not enough to agree on one place. That happens when things look alike, or with too few photos nearby."
        case .leftOut(.notInFile): "The cameras came from a file that doesn't list this photo. Choose Find Again to have Gossamer place all of them."
        case .leftOut(.noDetail):
            "Blurry, dark, or of something plain, like a bare wall. Hold the camera steady, or include something with texture."
        }
    }
}
