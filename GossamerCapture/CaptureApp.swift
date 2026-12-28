import SwiftUI

@main struct CaptureApp: App
{
    @State private var model = CaptureModel()

    var body: some Scene
    {
        WindowGroup { CaptureView(model: model).preferredColorScheme(.dark) }
    }
}
