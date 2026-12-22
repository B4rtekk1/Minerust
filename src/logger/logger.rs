use jiff::ZonedDateTime;
use lazy_static::lazy_static;
use std::fs::OpenOptions;
use std::io::Write;
use std::sync::Mutex;

pub enum LogLevel {
    Debug,
    Info,
    Warning,
    Error,
}

impl LogLevel {
    fn as_str(&self) -> &'static str {
        match self {
            LogLevel::Debug => "DEBUG",
            LogLevel::Info => "INFO",
            LogLevel::Warning => "WARNING",
            LogLevel::Error => "ERROR",
        }
    }
}

pub struct LogMessage {
    pub level: LogLevel,
    pub timestamp: String,
    pub message: String,
}

lazy_static! {
    static ref LOG_FILE: Mutex<Option<std::fs::File>> = Mutex::new(None);
}

pub fn init_logger(log_path: &str) {
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
        .expect("Could not open log file");
    let mut log_file = LOG_FILE.lock().unwrap();
    *log_file = Some(file);
}

pub fn log(level: LogLevel, message: &str) {
    let timestamp = ZonedDateTime::now()
        .strftime("%Y-%m-%d %H:%M:%S")
        .to_string();
    let log_message = LogMessage {
        level,
        timestamp,
        message: message.to_string(),
    };
    let formatted = format!(
        "[{}] [{}] {}\n",
        log_message.timestamp,
        log_message.level.as_str(),
        log_message.message
    );
    #[cfg(not(target_os = "android"))]
    print!("{}", formatted);
    #[cfg(target_os = "android")]
    logcat::write(&log_message.level, &log_message.message);
    if let Some(ref mut file) = *LOG_FILE.lock().unwrap() {
        let _ = file.write_all(formatted.as_bytes());
    }
}

/// Android discards stdout; messages go to the system log instead
/// (`adb logcat -s minerust`).
#[cfg(target_os = "android")]
mod logcat {
    use super::LogLevel;
    use std::ffi::{CString, c_char, c_int};

    #[link(name = "log")]
    unsafe extern "C" {
        fn __android_log_write(priority: c_int, tag: *const c_char, text: *const c_char) -> c_int;
    }

    pub fn write(level: &LogLevel, message: &str) {
        // `android_LogPriority` in android/log.h.
        let priority = match level {
            LogLevel::Debug => 3,
            LogLevel::Info => 4,
            LogLevel::Warning => 5,
            LogLevel::Error => 6,
        };
        // Longer lines would be cut off.
        for line in message.lines() {
            if let Ok(text) = CString::new(line) {
                // SAFETY: both pointers are valid NUL-terminated strings.
                unsafe { __android_log_write(priority, c"minerust".as_ptr(), text.as_ptr()) };
            }
        }
    }
}
