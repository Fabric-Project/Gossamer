import simd

extension ColmapLensModel
{
    static func known(_ number: Int32) throws -> ColmapLensModel
    {
        guard let model = ColmapLensModel(rawValue: number) else
        {
            throw unknown("number \(number)")
        }
        return model
    }

    static func named(_ name: String) throws -> ColmapLensModel
    {
        guard let model = allCases.first(where: { $0.name == name }) else
        {
            throw unknown(name)
        }
        return model
    }

    private static func unknown(_ name: String) -> GossamerError
    {
        .scene("these cameras have a lens type that Gossamer can't use yet (\(name)). Export them as OPENCV, or undistort the photos")
    }

    var name: String
    {
        switch self
        {
        case .simplePinhole: "SIMPLE_PINHOLE"
        case .pinhole: "PINHOLE"
        case .simpleRadial: "SIMPLE_RADIAL"
        case .radial: "RADIAL"
        case .openCV: "OPENCV"
        case .fullOpenCV: "FULL_OPENCV"
        }
    }

    /// How many numbers the files give
    var valueCount: Int
    {
        switch self
        {
        case .simplePinhole: 3
        case .pinhole, .simpleRadial: 4
        case .radial: 5
        case .openCV: 8
        case .fullOpenCV: 12
        }
    }

    func lens(width: Int, height: Int, _ values: [Double]) -> KnownLens
    {
        let hasOneFocal = [.simplePinhole, .simpleRadial, .radial].contains(self)
        let start = hasOneFocal ? 1 : 2
        var lens = KnownLens(
            width: width, height: height, focal: SIMD2(values[0], values[hasOneFocal ? 0 : 1]),
            center: SIMD2(values[start], values[start + 1]))
        let rest = Array(values[(start + 2)...])
        for (index, value) in rest.prefix(2).enumerated()
        {
            lens.radial[index] = value
        }
        if rest.count >= 4
        {
            lens.tangential = SIMD2(rest[2], rest[3])
        }
        for (index, value) in rest.dropFirst(4).enumerated()
        {
            lens.radial[2 + index] = value
        }
        return lens
    }
}
