#if os(macOS) // Moving splats are only made on Macs.
    extension MoviePreparation
    {
        /// Frames that are in memory together
        struct Batch
        {
            let range: Range<Int>
            /// Per shot
            let read: [[FrameQueue.Frame]]
            /// Those with silhouettes and depth
            let chosen: [Int]

            func chosenPhotos(_ shot: Int) -> [DecodedPhoto]
            {
                chosen.map { read[shot][$0 - range.lowerBound].photo }
            }
        }
    }
#endif
