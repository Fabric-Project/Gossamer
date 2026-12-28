import simd

extension ColmapModel
{
    /// One photo that COLMAP placed
    struct Image
    {
        let name: String
        let lensID: UInt32
        /// From the world to the camera
        let rotation: simd_double3x3
        let translation: SIMD3<Double>
        /// Where it shows which point
        private(set) var observations: [(position: SIMD2<Double>, point: UInt64)] = []

        init(name: String, lensID: UInt32, turn: simd_quatd, translation: SIMD3<Double>)
        {
            self.name = name
            self.lensID = lensID
            rotation = simd_double3x3(turn.normalized)
            self.translation = translation
        }

        /// Details that belong to no point have the highest number, or -1 in text.
        mutating func add(_ position: SIMD2<Double>, _ point: UInt64)
        {
            if point != .max
            {
                observations.append((position, point))
            }
        }

        /// How many pixels its points are off. Nil if it lists none.
        func medianError(_ lens: KnownLens, _ points: [UInt64: KnownCameras.Point]) -> Double?
        {
            let errors = observations.compactMap { position, id -> Double? in
                guard let point = points[id] else
                {
                    return nil
                }
                let place = rotation * point.position + translation
                return place.z > 0 ? simd_distance(lens.project(SIMD2(place.x, place.y) / place.z), position) : .infinity
            }.sorted()
            return errors.isEmpty ? nil : errors[errors.count / 2]
        }
    }
}
