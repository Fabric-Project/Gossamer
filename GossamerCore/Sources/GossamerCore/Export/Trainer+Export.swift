import Foundation

extension Trainer
{
    /// Saves the splats as a .ply file.
    public func write(to url: URL) throws
    {
        let degree = min(max(options.degree, 0), 3)
        try exported().writePLY(to: url, look: cameras?.look, degree: degree)
    }

    /// The splats where the cameras' own tool had them, if one did
    func exported() throws -> SplatModel
    {
        try origin.map { try state.model.moved(by: $0.inverse, device: gpu.device) } ?? state.model
    }
}
