mod app;
mod logger;
mod minerust_data;
mod multiplayer;
mod startup;
mod ui;
use logger::{LogLevel, log};
use startup::{install_panic_hook, setup_logger};

fn main() {
    if let Err(e) = setup_logger() {
        eprintln!("Could not initialize logger: {}", e);
        std::process::exit(1);
    }

    install_panic_hook();
    log(LogLevel::Info, "Starting Minerust...");

    if let Err(e) = app::run_game() {
        log(
            LogLevel::Error,
            &format!("Error occurred while starting game: {}", e),
        );
        std::process::exit(1);
    }
}
