#if os(iOS)
    import Foundation

    extension TakeRecorder
    {
        public struct Phone: Sendable
        {
            public var id: UUID, name, model: String, isMain: Bool
            public init(id: UUID, name: String, model: String, isMain: Bool)
            {
                self.id = id
                self.name = name
                self.model = model
                self.isMain = isMain
            }
        }
    }
#endif
