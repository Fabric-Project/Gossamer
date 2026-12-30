import SwiftUI

/// Adds pictures, or cameras that another tool worked out for them.
struct AddMenu: View
{
    let session: Session

    var body: some View
    {
        Menu("Add…", systemImage: "plus") {
            Button("Photos or Movies…", systemImage: "photo.on.rectangle") { session.choosePhotos() }
            Button("COLMAP Cameras…", systemImage: "camera.viewfinder") { session.chooseCameras() }.disabled(!session.canAddCameras)
        }
        .menuStyle(.button).fixedSize().help("Add photos, movies, or cameras from COLMAP")
    }
}
