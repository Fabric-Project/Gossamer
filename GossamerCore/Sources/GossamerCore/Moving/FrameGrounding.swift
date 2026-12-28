#if os(macOS) // Moving splats are only made on Macs.
    import simd

    /// Brings the depth that a network sees in the frames of one moment to the room's scale.
    struct FrameGrounding: Sendable
    {
        let roomMaps: [DepthMap]
        /// Per moment and camera
        let silhouettes: [[VisualHull.Silhouette]]
        /// Per camera, where nobody ever saw the room
        let isHidden: [@Sendable (SIMD2<Float>) -> Bool]
        let shots: [Reconstruction.Shot], ideal: [Camera]
        let lidar: Lidar?
        /// What LiDAR says about the room, by camera
        let measured: [Int: DepthMap]
        /// LiDAR's pictures per camera and moment
        let pictures: [[DepthPicture?]]

        func ground(_ raw: [DepthMap], moment: Int) -> [DepthMap]
        {
            var maps = raw
            let outlines = silhouettes[moment]
            DepthMap.fit(&maps, to: roomMaps) { i, at in outlines[i][at] == 0 && !isHidden[i](at) }
            if let lidar
            {
                for i in lidar.maps.keys
                {
                    if let map = measure(i, moment, lidar)
                    {
                        maps[i].ground(on: map)
                    }
                }
            }
            for i in maps.indices
            {
                maps[i].markPeople { outlines[i][core: $0] == 1 }
            }
            return maps
        }

        private func measure(_ i: Int, _ moment: Int, _ lidar: Lidar) -> DepthMap?
        {
            guard let picture = pictures[i][moment], var map = Lidar.map(picture, shots[i], ideal: ideal[i]) else
            {
                return nil
            }
            // Whoever is in front of something too close is closer still.
            for p in map.values.indices
            {
                let isTooClose = measured[i]!.values[p].isFinite && !lidar.maps[i]!.values[p].isFinite
                map.values[p] = isTooClose ? .infinity : map.values[p] * lidar.scale
            }
            return map
        }
    }
#endif
