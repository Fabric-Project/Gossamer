import Foundation
import GossamerCapture
import SwiftUI

extension RigStatus
{
    private static let lowBattery: Float = 0.2
    /// About 3 minutes of two cameras at 1920 x 1440, or 1 minute at 3840 x 2160
    private static let littleSpace: Int64 = 4_000_000_000

    /// The most pressing thing to look after on that phone, in few words
    var concern: String?
    {
        if activity == .failed
        {
            return activity.title
        }
        if clockError == nil
        {
            return "Getting in step"
        }
        if let note
        {
            return note
        }
        if let battery, battery < Self.lowBattery
        {
            return "\(Int(battery * 100))% battery"
        }
        if freeBytes < Self.littleSpace
        {
            return "Storage low"
        }
        return activity == .preparing ? activity.title : nil
    }

    var color: Color
    {
        if activity == .failed || activity == .recording
        {
            return .red
        }
        return concern == nil ? .green : .orange
    }
}
