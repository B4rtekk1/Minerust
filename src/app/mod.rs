mod bench;
mod game;
#[cfg(not(feature = "mobile"))]
mod gi;
#[cfg(not(feature = "mobile"))]
mod god_rays;
mod graphics;
mod init;
mod input;
mod keybinds;
#[cfg(target_os = "android")]
mod lifecycle;
mod performance;
#[cfg(not(feature = "mobile"))]
mod post;
mod render;
mod resize;
mod scene;
mod server;
mod settings;
#[cfg(not(feature = "mobile"))]
mod shadow_mask;
mod state;
mod texture_cache;
#[cfg(feature = "mobile")]
mod touch;
mod update;

#[cfg(target_os = "android")]
pub use game::run_android_game;
#[cfg(not(target_os = "android"))]
pub use game::run_game;
