#if os(iOS)
    import Foundation

    extension TakeRecorder
    {
        public struct Phone: Sendable
        {
            public var id: UUID, name, model: String, isMain: Bool
            /// Whether another phone that records along has the same name
            public var sharesName: Bool
            public init(id: UUID, name: String, model: String, isMain: Bool, sharesName: Bool = false)
            {
                self.id = id
                self.name = name
                self.model = model
                self.isMain = isMain
                self.sharesName = sharesName
            }
        }
    }
#endif
