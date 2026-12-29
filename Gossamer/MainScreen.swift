import GossamerCore
import SwiftUI
import simd

/// The scene fills the window. On top of it are what the splat is made from on the left, the photos below, and how it is made on the right.
struct MainScreen: View
{
    let session: Session
    @State private var skimmer = Skimmer()
    @AppStorage("showsProject") private var showsProject = true
    @AppStorage("mediaHeight") private var mediaHeight = 330.0
    /// Both from the top left of the window
    @State private var whole = CGRect.zero
    @State private var open = CGRect.zero

    /// The same on both sides, so that the scene is in the middle of the window, below the status.
    private static let side = 265.0
    private static let leastScene = 200.0, leastMedia = 150.0

    var body: some View
    {
        ZStack {
            PreviewView(viewport: session.viewport, margins: Margins(around: open, in: whole)) { session.select($0) }
                .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: { whole = $0 }
                .ignoresSafeArea()
            HStack(spacing: 0) {
                if showsProject
                {
                    ProjectSidebar(session: session).scrollContentBackground(.hidden).frame(width: Self.side).background(.thickMaterial)
                    Divider().ignoresSafeArea()
                }
                middle
                Divider().ignoresSafeArea()
                Sidebar(session: session).frame(width: Self.side).background(.thickMaterial)
            }
        }
        .toolbarBackgroundVisibility(.hidden, for: .windowToolbar)
        .toolbar {
            ToolbarItem(placement: .navigation) {
                Button(showsProject ? "Hide Sidebar" : "Show Sidebar", systemImage: "sidebar.leading") { showsProject.toggle() }
            }
            StatusToolbar(session: session, room: open.width)
            RunToolbar(session: session)
        }
    }

    private var middle: some View
    {
        GeometryReader { area in
            let most = max(area.size.height - Self.leastScene, Self.leastMedia)
            VStack(spacing: 0) {
                PathBar(session: session).background(.thickMaterial)
                scene
                HeightHandle(height: $mediaHeight, range: Self.leastMedia...most)
                media.frame(height: min(max(mediaHeight, Self.leastMedia), most)).background(.thickMaterial)
            }
        }
    }

    private var scene: some View
    {
        SceneArea(session: session)
            .overlay(alignment: .bottomLeading) {
                GeometryReader { area in
                    Loupe(skimmer: skimmer, frames: session.movieFrames, width: area.size.width).frame(
                        maxHeight: .infinity, alignment: .bottomLeading)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: { open = $0 }
    }

    @ViewBuilder private var media: some View
    {
        if let movies = session.movies
        {
            MovieTimeline(session: session, movies: movies, skimmer: skimmer, frames: session.movieFrames).id(movies.movies)
        }
        else
        {
            PhotoArea(session: session)
        }
    }
}
