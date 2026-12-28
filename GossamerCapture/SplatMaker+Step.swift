import Foundation
import GossamerCore
import Observation
import UIKit
import os

@available(iOS 18, *) extension SplatMaker
{
    enum Step: Equatable
    {
        case picking(Double)
        case choosing
        case working(String, Double, remaining: Double)
        case done(splats: Int, match: Double, heldMatch: Double?)
        case failed(String)
    }
}
