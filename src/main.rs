mod app;
mod logger;
mod minerust_data;
mod multiplayer;
mod ui;
use logger::{LogLevel, init_logger, log};
use minerust_data::data;
use std::fs;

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

/// Writes panics to the log file before the default hook runs. Release builds
/// on Windows lose stderr when the console closes, so without this a crash
/// report's log just stops at the last info line.
fn install_panic_hook() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic_info| {
        let thread = std::thread::current();
        let backtrace = std::backtrace::Backtrace::force_capture();
        log(
            LogLevel::Error,
            &format!(
                "Panic on thread '{}': {panic_info}\n{backtrace}",
                thread.name().unwrap_or("<unnamed>")
            ),
        );
        default_hook(panic_info);
    }));
}

fn setup_logger() -> Result<(), Box<dyn std::error::Error>> {
    let proj_dirs = data::get_project_dirs()?;

    let log_dir = proj_dirs.data_dir().join("logs");
    fs::create_dir_all(&log_dir)?;
    let timestamp = jiff::ZonedDateTime::now()
        .strftime("%Y-%m-%d_%H-%M-%S")
        .to_string();
    let log_path = log_dir.join(format!("minerust-{}.log", timestamp));
    let log_path_str = log_path
        .to_str()
        .ok_or("File path contains illegal chars")?;

    init_logger(log_path_str);
    // The library has its own logger instance (content and mod loading log
    // through it); point it at the same file.
    minerust::init_logger(log_path_str);
    Ok(())
}
