//! The child process of host's tests: maps `VICTORY_EXE` with a test table and runs it.
//! `PROBE_HOLD_BASE=1` takes the exe's preferred base first, so the mapper must relocate.

unsafe extern "system" fn answer(x: u32) -> u32 {
    x + 1
}

/// The tests' call hook: what the hooked call returned and its arguments.
unsafe extern "system" fn hook(ret: usize, a: usize, b: usize, c: usize, _d: usize) {
    println!("probe: hook saw {ret} {a} {b} {c}");
}

/// A present: the meter hears of it, with a card time of 20 ms.
unsafe extern "system" fn present() {
    host::meter::card(20.0, false);
    host::meter::count("probe draws skipped", 2, true);
    host::meter::count("probe pipelines made", 1, false);
    host::meter::gauge("probe level", 7.0);
    host::meter::present();
    // The call-to-screen meter: the frame was issued from the end of the last present to this
    // one (the test exe's pace); shown at the compositor's first blank after it.
    let k = host::frames::present_called();
    host::frames::presented(k, 0);
    host::frames::no_dxgi_stats();
    host::frames::issuing();
}

unsafe extern "system" fn hook2(ret: usize, _a: usize, _b: usize, _c: usize, _d: usize) {
    println!("probe: second hook saw {ret}");
}
unsafe extern "system" fn inline(a: usize, b: usize, c: usize, _d: usize) {
    println!("probe: inline saw {a} {b} {c}");
}

static TABLE: [host::Export; 5] = [
    host::Export { dll: "site", name: "testee_call2", addr: hook2 as *const std::ffi::c_void },
    host::Export { dll: "site", name: "testee_inline", addr: inline as *const std::ffi::c_void },
    host::Export { dll: "xtest.dll", name: "XTestPresent", addr: present as *const std::ffi::c_void },
    host::Export { dll: "xtest.dll", name: "XTestAnswer", addr: answer as *const std::ffi::c_void },
    host::Export { dll: "site", name: "testee_call", addr: hook as *const std::ffi::c_void },
];

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn VirtualAlloc(addr: usize, size: usize, kind: u32, protect: u32) -> usize;
}

fn main() {
    if std::env::var_os("PROBE_HOLD_BASE").is_some() {
        assert_ne!(unsafe { VirtualAlloc(0x1_4000_0000, 0x10000, 0x2000, 1) }, 0);
    }
    host::run(&[&TABLE])
}
