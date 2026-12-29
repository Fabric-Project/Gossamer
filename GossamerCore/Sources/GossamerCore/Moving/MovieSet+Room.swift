#if os(macOS) // Moving splats are only made on Macs.
    extension MovieSet
    {
        /// What a camera sees without whoever moves
        struct Room
        {
            var info: PhotoInfo, photo: DecodedPhoto
            /// 1 where somebody hides it nearly always
            var hidden: Shared<UInt8>
            var hasPeople: Bool
        }
    }
#endif
