//! Host memory-pressure listener (Darwin `libdispatch`).
//!
//! iOS terminates an app that exceeds its memory limit after warning it first.
//! Registering a `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` source lets the engine
//! release cached guest pages and TLB backing automatically without requiring
//! embedder cooperation.

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

/// `DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL`.
const SHORT: usize = 0x02 | 0x04;

unsafe extern "C" {
    static _dispatch_source_type_memorypressure: c_void;
    fn dispatch_source_create(
        kind: *const c_void,
        handle: usize,
        mask: usize,
        queue: *mut c_void,
    ) -> *mut c_void;
    fn dispatch_source_set_event_handler_f(
        source: *mut c_void,
        handler: Option<extern "C" fn(*mut c_void)>,
    );
    fn dispatch_resume(object: *mut c_void);
    fn malloc_zone_pressure_relief(zone: *mut c_void, goal: usize) -> usize;
}

static INSTALL_LOCK: Mutex<()> = Mutex::new(());
static GIVE_BACK: OnceLock<fn()> = OnceLock::new();

/// Call `give_back` whenever the host signals memory pressure. The first
/// successful installation wins.
pub(crate) fn on_shortage(give_back: fn()) {
    let _guard = INSTALL_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    if GIVE_BACK.get().is_some() {
        return;
    }
    // SAFETY: follows libdispatch's documented order: a newly created source
    // starts suspended, has its handler installed, and is then resumed. Null
    // queue uses the default global queue; the source is intentionally static.
    unsafe {
        let source = dispatch_source_create(
            &raw const _dispatch_source_type_memorypressure,
            0,
            SHORT,
            std::ptr::null_mut(),
        );
        if source.is_null() {
            return;
        }
        let _ = GIVE_BACK.set(give_back);
        dispatch_source_set_event_handler_f(source, Some(short));
        dispatch_resume(source);
    }
}

/// Whether [`on_shortage`] has been installed.
pub fn installed() -> bool {
    GIVE_BACK.get().is_some()
}

extern "C" fn short(_context: *mut c_void) {
    if let Some(&give_back) = GIVE_BACK.get() {
        // Never unwind across an `extern "C"` libdispatch callback.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(give_back));
    }
    // SAFETY: null targets every malloc zone; 0 asks for maximum relief.
    unsafe { malloc_zone_pressure_relief(std::ptr::null_mut(), 0) };
}
