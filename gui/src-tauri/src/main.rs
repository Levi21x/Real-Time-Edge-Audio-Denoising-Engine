// Prevents additional console window on Windows in release, DO NOT REMOVE!!
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::process::{Child, Command};
use std::sync::Mutex;

use tauri::{
    AppHandle, Manager, SystemTray, SystemTrayEvent,
    SystemTrayMenu, CustomMenuItem, SystemTrayMenuItem,
};

// ---------------------------------------------------------------------------
// Backend process manager
// ---------------------------------------------------------------------------

struct BackendProcess(Mutex<Option<Child>>);

/// Spawn the Python backend server as a sidecar process.
/// The backend binary path is resolved relative to the app resources directory.
fn spawn_backend(app_handle: &AppHandle) -> Result<Child, String> {
    let resource_path = app_handle
        .path_resolver()
        .resolve_resource("backend/backend_server.exe")
        .or_else(|| {
            app_handle
                .path_resolver()
                .resolve_resource("backend/backend_server")
        })
        .ok_or_else(|| "backend_server binary not found in resources".to_string())?;

    let model_path = app_handle
        .path_resolver()
        .resolve_resource("model/denoiser.onnx")
        .unwrap_or_else(|| resource_path.parent().unwrap().join("denoiser.onnx"));

    let child = Command::new(&resource_path)
        .arg("--model")
        .arg(model_path.to_str().unwrap_or("denoiser.onnx"))
        .arg("--port")
        .arg("8765")
        .spawn()
        .map_err(|e| format!("Failed to spawn backend: {e}"))?;

    println!("[Tauri] Backend spawned (PID: {})", child.id());
    Ok(child)
}

// ---------------------------------------------------------------------------
// Tauri commands
// ---------------------------------------------------------------------------

/// Returns the WebSocket server URL.
#[tauri::command]
fn get_ws_url() -> String {
    "ws://127.0.0.1:8765".to_string()
}

/// Gracefully stop the backend process.
#[tauri::command]
fn stop_backend(state: tauri::State<BackendProcess>) {
    if let Ok(mut guard) = state.0.lock() {
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            println!("[Tauri] Backend process terminated.");
        }
    }
}

// ---------------------------------------------------------------------------
// System tray setup
// ---------------------------------------------------------------------------

fn build_tray() -> SystemTray {
    let show  = CustomMenuItem::new("show",    "Show Window");
    let quit  = CustomMenuItem::new("quit",    "Quit");
    let sep   = SystemTrayMenuItem::Separator;
    let menu  = SystemTrayMenu::new()
        .add_item(show)
        .add_native_item(sep)
        .add_item(quit);

    SystemTray::new().with_menu(menu)
}

fn handle_tray_event(app: &AppHandle, event: SystemTrayEvent) {
    match event {
        SystemTrayEvent::MenuItemClick { id, .. } => match id.as_str() {
            "show" => {
                if let Some(window) = app.get_window("main") {
                    let _ = window.show();
                    let _ = window.set_focus();
                }
            }
            "quit" => {
                stop_backend(app.state::<BackendProcess>());
                app.exit(0);
            }
            _ => {}
        },
        // Double-click the tray icon to toggle window
        SystemTrayEvent::DoubleClick { .. } => {
            if let Some(window) = app.get_window("main") {
                if window.is_visible().unwrap_or(false) {
                    let _ = window.hide();
                } else {
                    let _ = window.show();
                    let _ = window.set_focus();
                }
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    tauri::Builder::default()
        .system_tray(build_tray())
        .on_system_tray_event(handle_tray_event)
        .manage(BackendProcess(Mutex::new(None)))
        .invoke_handler(tauri::generate_handler![get_ws_url, stop_backend])
        .setup(|app| {
            // Spawn the Python backend on startup
            let handle = app.handle();
            match spawn_backend(&handle) {
                Ok(child) => {
                    if let Ok(mut guard) = app.state::<BackendProcess>().0.lock() {
                        *guard = Some(child);
                    }
                }
                Err(e) => {
                    eprintln!("[Tauri] WARNING: {e}");
                    eprintln!("[Tauri] Proceeding without backend (stub mode).");
                }
            }

            // Hide main window initially — user opens via tray
            #[cfg(not(debug_assertions))]
            if let Some(window) = app.get_window("main") {
                let _ = window.hide();
            }

            Ok(())
        })
        .on_window_event(|event| {
            // Intercept close button → hide to tray instead of quitting
            if let tauri::WindowEvent::CloseRequested { api, .. } = event.event() {
                event.window().hide().unwrap_or(());
                api.prevent_close();
            }
        })
        .run(tauri::generate_context!())
        .expect("Error running Tauri application");
}
