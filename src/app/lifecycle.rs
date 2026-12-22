//! Android takes the window away whenever the game is hidden and hands out a
//! new one when it is shown again; only the surface has to follow.

use std::sync::OnceLock;

use winit::platform::android::activity::AndroidApp;

use super::state::State;
use crate::logger::{LogLevel, log};
use crate::ui::menu::GameState;

static ANDROID_APP: OnceLock<AndroidApp> = OnceLock::new();

/// Remembers the app for [`show_keyboard`].
pub fn set_android_app(app: AndroidApp) {
    let _ = ANDROID_APP.set(app);
}

/// Shows or hides the on-screen keyboard. `Window::set_ime_allowed` only asks
/// for it "implicitly", which Android turns down in landscape.
pub fn show_keyboard(show: bool) {
    if let Some(app) = ANDROID_APP.get() {
        if show {
            app.show_soft_input(false);
        } else {
            app.hide_soft_input(false);
        }
    }
}

impl State {
    /// The game is being hidden: Android may kill it without further notice,
    /// so the world is saved now.
    pub fn suspend(&mut self) {
        if self.has_entered_world && self.network_tx.is_none() {
            self.save_world_to_disk();
        }
        if self.game_state == GameState::Playing {
            self.open_pause_menu();
        }
        self.touch = Default::default();
        // Must be gone before this event has been handled.
        self.surface = None;
    }

    /// The game is shown (again): draws to the new window.
    pub fn resume_surface(&mut self) {
        match self.instance.create_surface(self.window.clone()) {
            Ok(surface) => {
                self.surface = Some(surface);
                self.resize(self.window.inner_size());
            }
            Err(error) => log(
                LogLevel::Error,
                &format!("Failed to recreate the surface: {error}"),
            ),
        }
    }
}
