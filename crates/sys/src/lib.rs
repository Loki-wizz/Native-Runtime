//! sys: answers for the console-only system functions: system services, lifecycle, input,
//! audio, the processor and affinity answers.

use std::ffi::c_void;

mod runtime;
mod tasks;

/// The console-only imports this crate answers, for the binder in `host`.
pub fn exports() -> host::Exports {
    &EXPORTS
}

static EXPORTS: [host::Export; 10] = [
    host::Export { dll: "xgameruntime.dll", name: "InitializeApiImplEx2", addr: runtime::initialize_ex2 as *const c_void },
    host::Export { dll: "xgameruntime.dll", name: "InitializeApiImplEx", addr: runtime::initialize_ex as *const c_void },
    host::Export { dll: "xgameruntime.dll", name: "InitializeApiImpl", addr: runtime::initialize as *const c_void },
    host::Export { dll: "xgameruntime.dll", name: "UninitializeApiImpl", addr: runtime::uninitialize as *const c_void },
    host::Export { dll: "xgameruntime.dll", name: "XErrorReport", addr: runtime::error_report as *const c_void },
    host::Export { dll: "xgameruntime.dll", name: "QueryApiImpl", addr: runtime::query_api as *const c_void },
    host::Export { dll: "api-ms-win-core-psm-appnotify-l1-1-0.dll", name: "RegisterAppStateChangeNotification", addr: register_notice as *const c_void },
    host::Export { dll: "api-ms-win-core-psm-appnotify-l1-1-0.dll", name: "UnregisterAppStateChangeNotification", addr: unregister_notice as *const c_void },
    host::Export { dll: "api-ms-win-core-psm-appnotify-l1-1-1.dll", name: "RegisterAppConstrainedChangeNotification", addr: register_notice as *const c_void },
    host::Export { dll: "api-ms-win-core-psm-appnotify-l1-1-1.dll", name: "UnregisterAppConstrainedChangeNotification", addr: unregister_notice as *const c_void },
];

// The lifecycle notices (exe: X-103, X-181): suspend/resume and constrained/unconstrained.
// A PC never suspends or constrains a running game, so a registration is accepted, kept and
// never called. Same signatures for both kinds: (routine, context, out registration) -> 0.
static NOTICES: host::Counter = host::Counter::new("sys: lifecycle notices registered (a PC never sends them)");

unsafe extern "system" fn register_notice(routine: usize, ctx: usize, out: *mut usize) -> u32 {
    if routine == 0 || out.is_null() {
        return 87; // ERROR_INVALID_PARAMETER
    }
    NOTICES.hit();
    *out = Box::leak(Box::new([routine, ctx])) as *const _ as usize;
    0
}
unsafe extern "system" fn unregister_notice(_registration: usize) {}
