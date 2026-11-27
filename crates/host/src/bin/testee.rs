//! A small exe of ours that stands in for the game in host's tests: it is mapped by the
//! probe, imports a console-style DLL that does not exist, uses thread-local storage and
//! start notices on threads it makes itself, throws and catches across its own frames, and
//! (with TESTEE_DLL) loads a DLL of the "game folder" at run time.

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

#[link(name = "xtest", kind = "raw-dylib")]
extern "system" {
    fn XTestAnswer(x: u32) -> u32;
    fn XTestMissing() -> u32;
    fn XTestPresent();
}

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryW(name: *const u16) -> usize;
    fn GetProcAddress(m: usize, name: *const u8) -> usize;
    fn GetModuleHandleW(name: *const u16) -> usize;
}

extern "C" {
    static __ImageBase: u8;
}

thread_local! {
    static T: Cell<u64> = const { Cell::new(0x5eed_1234) };
}

/// Our own TLS callback: which notices reached this image.
static SEEN: AtomicU32 = AtomicU32::new(0);
unsafe extern "system" fn notice(_: *mut c_void, reason: u32, _: *mut c_void) {
    SEEN.fetch_or(1 << reason, Ordering::SeqCst);
}
#[used]
#[link_section = ".CRT$XLB"]
static NOTICE: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) = notice;

/// A call the tests hook: `testee_caller` reaches `testee_target` through a 5-byte call.
#[inline(never)]
#[no_mangle]
extern "system" fn testee_target(a: usize, b: usize, c: usize) -> usize {
    std::hint::black_box(a + b * 10 + c * 100)
}
#[inline(never)]
#[no_mangle]
extern "system" fn testee_caller() -> usize {
    testee_target(std::hint::black_box(1), std::hint::black_box(2), std::hint::black_box(3)) + 1
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

/// This exe's TLS block is in slot 0 of the thread's vector, as Windows' loader gives an exe
/// (the game's exe relies on it). True when T lies inside the block slot 0 points at.
fn in_slot_zero() -> bool {
    let teb: usize;
    unsafe { std::arch::asm!("mov {}, gs:[0x30]", out(reg) teb) };
    let block = unsafe { *((*((teb + 0x58) as *const usize)) as *const usize) };
    let t = T.with(|c| c as *const Cell<u64> as usize);
    t >= block && t < block + 0x10000
}

fn main() {
    let base = unsafe { &__ImageBase as *const u8 as usize };
    if std::env::var_os("TESTEE_PRINT").is_some() {
        println!("testee: target {:#x} caller {:#x}", testee_target as *const () as usize - base, testee_caller as *const () as usize - base);
        return;
    }
    if std::env::var_os("TESTEE_PRESENT").is_some() {
        for _ in 0..60 {
            std::thread::sleep(std::time::Duration::from_millis(25));
            unsafe { XTestPresent() };
        }
        println!("testee: presented");
        return;
    }
    if std::env::var_os("TESTEE_HOOK").is_some() {
        println!("testee: hooked call gave {}", testee_caller());
        return;
    }
    assert!(in_slot_zero(), "the exe's TLS block is slot 0 on the entry thread");
    assert_eq!(SEEN.load(Ordering::SeqCst), 1 << 1, "only the process start notice before main");
    assert_eq!(unsafe { GetModuleHandleW(std::ptr::null()) }, unsafe { &__ImageBase as *const u8 as usize }, "GetModuleHandle(NULL) is this image");
    assert_eq!(unsafe { XTestAnswer(41) }, 42);
    assert_eq!(T.get(), 0x5eed_1234, "the TLS template on the entry thread");
    T.set(1);
    let (seen, caught) = std::thread::spawn(|| {
        assert!(in_slot_zero(), "the exe's TLS block is slot 0 on a thread it made");
        let seen = T.get();
        T.set(2);
        (seen, std::panic::catch_unwind(|| panic!("testee: thrown on purpose")).is_err())
    }).join().unwrap();
    assert_eq!(seen, 0x5eed_1234, "the TLS template on a thread the testee made");
    assert!(caught);
    assert_eq!(T.get(), 1);
    assert_eq!(SEEN.load(Ordering::SeqCst), 0b1110, "thread start and end notices");

    // A console DLL asked for at run time answers from our tables, or with stop thunks.
    let x = unsafe { LoadLibraryW(wide("xtest.dll").as_ptr()) };
    assert_ne!(x, 0);
    let f = unsafe { GetProcAddress(x, b"XTestAnswer\0".as_ptr()) };
    assert_eq!(unsafe { std::mem::transmute::<usize, extern "system" fn(u32) -> u32>(f)(1) }, 2);
    assert_ne!(unsafe { GetProcAddress(x, b"XTestMissing\0".as_ptr()) }, 0);

    if std::env::var_os("TESTEE_DLL").is_some() {
        let d = unsafe { LoadLibraryW(wide("testdll.dll").as_ptr()) };
        assert_ne!(d, 0, "testdll.dll from the game folder");
        let tls: extern "system" fn() -> u64 = unsafe { std::mem::transmute(GetProcAddress(d, b"testdll_tls\0".as_ptr())) };
        let reasons: extern "system" fn() -> u32 = unsafe { std::mem::transmute(GetProcAddress(d, b"testdll_reasons\0".as_ptr())) };
        assert_eq!(reasons(), 1 << 1, "the DLL's entry ran with the process start");
        assert_eq!(tls(), 0xd11_5eed, "the DLL's TLS template here");
        assert_eq!(tls(), 0xd11_5eed + 1);
        assert_eq!(std::thread::spawn(move || tls()).join().unwrap(), 0xd11_5eed, "the DLL's TLS template on a new thread");
        assert_eq!(reasons(), 0b1110, "the DLL saw the thread start and end");
        println!("testee: dll ok");
    }
    println!("testee: exe {}", std::env::current_exe().unwrap().display());
    if std::env::var_os("TESTEE_CRASH").is_some() {
        unsafe { std::ptr::write_volatile(std::hint::black_box(8usize) as *mut u32, 1) };
    }
    if std::env::var_os("TESTEE_MISSING").is_some() {
        unsafe { XTestMissing() };
    }
    println!("testee ok");
}
