//! xgameruntime.dll, the console's system services (PLAN section 9). The game loads it at
//! run time, starts it with one of three Initialize forms and reaches every service through
//! QueryApiImpl, which hands back an object per interface (exe: X-91, X-92; the contract is
//! request A-05 to lane X, inferred until answered).
//!
//! Until each interface is written, QueryApiImpl answers with an object whose every method
//! stops loudly, naming the interface's two GUIDs and the slot: the run names the next piece.

use super::c_void;
use std::collections::HashMap;
use std::sync::Mutex;


static STARTED: host::Counter = host::Counter::new("sys: xgameruntime started (answered: running)");
static QUERIES: host::Counter = host::Counter::new("sys: xgameruntime QueryApiImpl calls");
static UNWRITTEN_IFACES: host::Counter = host::Counter::new("sys: xgameruntime interfaces handed out unwritten");
static ERRORS: host::Counter = host::Counter::new("sys: xgameruntime XErrorReport calls");

// exe: X-92 (verified call; the argument meanings inferred, A-05)
pub(crate) unsafe extern "system" fn initialize_ex2(a: u64, b: u64, flags: u32, arg: usize) -> i32 {
    if STARTED.hit() == 1 {
        host::log!("sys: xgameruntime InitializeApiImplEx2({a:#x}, {b:#x}, {flags:#x}, {arg:#x}): running");
    }
    0
}
pub(crate) unsafe extern "system" fn initialize_ex(a: u64, b: u64, flags: u32) -> i32 {
    initialize_ex2(a, b, flags, 0)
}
pub(crate) unsafe extern "system" fn initialize(a: u64, b: u64) -> i32 {
    initialize_ex2(a, b, 0, 0)
}
pub(crate) unsafe extern "system" fn uninitialize() -> i32 {
    host::log!("sys: xgameruntime UninitializeApiImpl");
    0
}
pub(crate) unsafe extern "system" fn error_report(hr: i32, text: *const i8) -> i32 {
    ERRORS.hit();
    let t = if text.is_null() { String::new() } else { std::ffi::CStr::from_ptr(text).to_string_lossy().into_owned() };
    host::log!("sys: xgameruntime XErrorReport {hr:#010x} {t}");
    0
}

fn guid(p: *const u8) -> String {
    if p.is_null() {
        return "null".into();
    }
    let g = unsafe { std::slice::from_raw_parts(p, 16) };
    let d1 = u32::from_le_bytes(g[0..4].try_into().unwrap());
    let d2 = u16::from_le_bytes(g[4..6].try_into().unwrap());
    let d3 = u16::from_le_bytes(g[6..8].try_into().unwrap());
    let tail: String = g[8..].iter().enumerate().map(|(i, b)| format!("{}{b:02x}", if i == 2 { "-" } else { "" })).collect();
    format!("{d1:08x}-{d2:04x}-{d3:04x}-{tail}")
}

/// Every interface object is COM-shaped: the game releases it (slot 2) after each use.
unsafe extern "system" fn query_interface(_this: usize, _iid: *const u8, out: *mut usize) -> i32 {
    host::stub!("sys: xgameruntime QueryInterface on a runtime object (answered: no interface)");
    if !out.is_null() {
        *out = 0;
    }
    0x8000_4002u32 as i32
}
unsafe extern "system" fn add_ref(_this: usize) -> u32 {
    1
}
unsafe extern "system" fn release(_this: usize) -> u32 {
    1
}

/// The methods written so far, by interface: (slot, function).
fn written(_provider: &str, iface: &str) -> Vec<(usize, usize)> {
    let mut v = vec![(0, query_interface as *const () as usize), (1, add_ref as *const () as usize), (2, release as *const () as usize)];
    use crate::tasks as t;
    match iface {
        // The task queue (exe: forwarders read, A-05).
        "073b7dcb-1fcf-4030-94be-e3c9eb623428" => v.extend([
            (12, t::create as *const () as usize),
            (16, t::dispatch as *const () as usize),
            (17, t::close as *const () as usize),
            (22, t::terminate as *const () as usize),
            (29, t::ensure as *const () as usize),
        ]),
        _ => {}
    }
    v
}

/// Slots an unwritten interface gets; a method past them is not a stop but a wild call, so
/// it is generous.
const SLOTS: usize = 128;

// exe: X-92; signature (provider GUID, interface GUID, out object) inferred, A-05
pub(crate) unsafe extern "system" fn query_api(provider: *const u8, iface: *const u8, out: *mut *mut c_void) -> i32 {
    QUERIES.hit();
    if out.is_null() {
        return 0x8000_4003u32 as i32; // E_POINTER
    }
    static MADE: Mutex<Option<HashMap<(String, String), usize>>> = Mutex::new(None);
    let key = (guid(provider), guid(iface));
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let obj = *made.get_or_insert_with(HashMap::new).entry(key.clone()).or_insert_with(|| {
        let n = written(&key.0, &key.1).len();
        if n <= 3 {
            UNWRITTEN_IFACES.hit();
        }
        host::log!("sys: xgameruntime QueryApiImpl {} {}: {} of its methods written, the rest stop", key.0, key.1, n);
        let what = format!("xgameruntime {}", key.1);
        let known = written(&key.0, &key.1);
        let table: Vec<usize> = (0..SLOTS).map(|i| match known.iter().find(|(s, _)| *s == i) {
            Some(&(_, f)) => f,
            None => host::unwritten(&what, &format!("slot {i} (+{:#x})", 8 * i)) as usize,
        }).collect();
        let table = Box::leak(table.into_boxed_slice());
        Box::leak(Box::new([table.as_ptr() as usize, 0usize])) as *const _ as usize
    });
    *out = obj as *mut c_void;
    0
}

#[cfg(test)]
mod tests {
    #[test]
    fn guids_print_in_registry_form() {
        let g: [u8; 16] = [0x78, 0x56, 0x34, 0x12, 0xbc, 0x9a, 0xf0, 0xde, 1, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(super::guid(g.as_ptr()), "12345678-9abc-def0-0102-030405060708");
    }
}
