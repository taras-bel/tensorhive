//! TensorHive desktop — native GUI for the GGUF engine (cpui, Opaline style).

mod app;
mod chat;
mod engine;
mod markdown;
#[path = "../../mobile/src-tauri/src/models.rs"]
mod models;
mod theme;
mod widgets;

fn main() -> Result<(), cpui::Error> {
    cpui::run(
        cpui::Options::new("tensorhive")
            .size(1180, 800)
            .min_size(640, 480)
            .themes(theme::light(), theme::dark()),
        app::HiveApp::new(),
    )
}
