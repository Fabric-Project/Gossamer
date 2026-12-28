import Foundation
import Metal
import simd

extension GossamerError: LocalizedError
{
    public var errorDescription: String?
    {
        switch self
        {
        case .unsupportedDevice: "Gossamer needs a Mac with Apple silicon, or an iPhone 12 or newer."
        case .gpu(let reason) where reason.contains("memory"): "There is not enough memory. Try a smaller training size or fewer photos."
        case .gpu(let reason): "The graphics processor reported a problem: \(reason)"
        case .scene(let reason): reason.prefix(1).uppercased() + reason.dropFirst() + (reason.hasSuffix(".") ? "" : ".")
        case .model: "This copy of Gossamer is incomplete. Please install it again."
        }
    }
}
