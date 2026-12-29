import GossamerCore
import SwiftUI
import simd

/// What the splat is made from on the left, the scene above its photos, and how it is made on the right.
struct MainScreen: View
{
    let session: Session
    @State private var skimmer = Skimmer()
    /// For the status, above the column in the middle
    @State private var statusRoom = 0.0
    @State private var columns = NavigationSplitViewVisibility.all
    @AppStorage("showsInspector") private var showsInspector = true

    private var showsProject: Bool { columns != .detailOnly }

    var body: some View
    {
        NavigationSplitView(columnVisibility: $columns) {
            ProjectSidebar(session: session).navigationSplitViewColumnWidth(min: 220, ideal: 240, max: 320)
                .toolbar {
                    // Pushes the buttons to the edge of the sidebar.
                    if showsProject
                    {
                        ToolbarItem(placement: .primaryAction) { Spacer() }
                    }
                    RunToolbar(session: session)
                }
        } detail: {
            VStack(spacing: 0) {
                PathBar(session: session)
                VSplitView {
                    SceneArea(session: session)
                        .overlay(alignment: .bottomLeading) {
                            GeometryReader { area in
                                Loupe(
                                    skimmer: skimmer, frames: session.movieFrames, width: area.size.width, timecode: session.movies?.timecode
                                ).frame(maxHeight: .infinity, alignment: .bottomLeading)
                            }
                        }
                        .frame(maxWidth: .infinity, minHeight: 200, idealHeight: 560, maxHeight: .infinity)
                    Group {
                        if let movies = session.movies
                        {
                            MovieTimeline(session: session, movies: movies, skimmer: skimmer, frames: session.movieFrames).id(movies.movies)
                        }
                        else
                        {
                            PhotoArea(session: session)
                        }
                    }
                    .frame(maxWidth: .infinity, minHeight: 150, idealHeight: 330, maxHeight: .infinity)
                }
            }
            .onGeometryChange(for: Double.self) { $0.size.width } action: { statusRoom = room(above: $0) }
            .toolbar { StatusToolbar(session: session, room: statusRoom) }
        }
        // Out here it reaches up into the toolbar, which keeps the status centered above the scene.
        .inspector(isPresented: $showsInspector) {
            // Without this, its texts ask for a height as if they had next to no width, and push the rest out of the window.
            GeometryReader { area in
                Sidebar(session: session).frame(width: area.size.width, height: area.size.height)
            }
            .inspectorColumnWidth(min: 260, ideal: 270, max: 360)
            .toolbar { InspectorToolbar(isShown: $showsInspector) }
        }
    }

    /// Without the project sidebar, its buttons move next to the status. As much stays free on the other side, so that it is centered.
    /// A closed inspector keeps its room: a status that is too wide while it opens is moved out of sight, and stays there.
    private func room(above width: Double) -> Double
    {
        let buttons = showsProject ? 0.0 : 420
        let inspector = showsInspector ? 0.0 : 270
        return width - 40 - buttons - inspector
    }
}
