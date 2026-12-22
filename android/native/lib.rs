//! Entry point of the Android app. Built as `libminerust_android.so` (an
//! `example` target of the main package, so it shares its dependencies) by
//! android/app/build.gradle and loaded by the app's activity.
#![cfg(target_os = "android")]

#[path = "../../src/app/mod.rs"]
mod app;
#[path = "../../src/logger/mod.rs"]
mod logger;
#[path = "../../src/minerust_data/mod.rs"]
mod minerust_data;
#[path = "../../src/multiplayer/mod.rs"]
mod multiplayer;
#[path = "../../src/startup.rs"]
mod startup;
#[path = "../../src/ui/mod.rs"]
mod ui;

use std::error::Error;
use std::ffi::CString;
use std::fs;
use std::io::Read;

use logger::{LogLevel, log};
use winit::platform::android::activity::AndroidApp;

/// Files the game reads at run time; everything else is compiled in.
const ASSETS: [&str; 3] = ["textures.png", "blocks.json", "items.json"];

#[unsafe(no_mangle)]
fn android_main(app: AndroidApp) {
    startup::install_panic_hook();
    let result = prepare_files(&app)
        .and_then(|()| startup::setup_logger())
        .and_then(|()| {
            log(LogLevel::Info, "Starting Minerust...");
            app::run_android_game(app)
        });
    if let Err(error) = result {
        log(
            LogLevel::Error,
            &format!("Error occurred while starting game: {error}"),
        );
    }
}

/// Environment variables of the benchmark app (android/README.md), one per
/// system property: `adb shell setprop debug.minerust.0 MINERUST_BENCH=25`.
fn read_benchmark_variables() {
    use std::ffi::{CStr, c_char, c_int};
    unsafe extern "C" {
        fn __system_property_get(name: *const c_char, value: *mut c_char) -> c_int;
    }
    for index in 0..10 {
        let Ok(name) = CString::new(format!("debug.minerust.{index}")) else {
            continue;
        };
        // PROP_VALUE_MAX, including the terminating NUL.
        let mut value = [0 as c_char; 92];
        // SAFETY: `name` is NUL-terminated and `value` as large as required.
        unsafe { __system_property_get(name.as_ptr(), value.as_mut_ptr()) };
        // SAFETY: the buffer started zeroed, so it holds a NUL.
        let text = unsafe { CStr::from_ptr(value.as_ptr()) }.to_string_lossy();
        if let Some((key, value)) = text.split_once('=')
            && key.starts_with("MINERUST_")
        {
            // SAFETY: no other thread of the game is running yet.
            unsafe { std::env::set_var(key, value) };
        }
    }
}

/// Makes the app's private folder the working and home directory, where the
/// game keeps its world, settings and logs, and unpacks the assets there: it
/// opens them as ordinary files.
fn prepare_files(app: &AndroidApp) -> Result<(), Box<dyn Error>> {
    let root = app
        .internal_data_path()
        .ok_or("Android reported no data folder")?;
    fs::create_dir_all(root.join("assets"))?;
    std::env::set_current_dir(&root)?;
    // SAFETY: no other thread of the game is running yet.
    unsafe { std::env::set_var("HOME", &root) };
    // Only the separate benchmark app: a benchmark replaces the saved world.
    if root.to_string_lossy().contains("com.minerust.game.bench") {
        read_benchmark_variables();
    }

    let manager = app.asset_manager();
    for name in ASSETS {
        let mut asset = manager
            .open(&CString::new(name)?)
            .ok_or_else(|| format!("{name} is missing from the APK"))?;
        let mut bytes = Vec::new();
        asset.read_to_end(&mut bytes)?;
        fs::write(root.join("assets").join(name), bytes)?;
    }
    Ok(())
}
