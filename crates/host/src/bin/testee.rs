//! A small exe of ours that stands in for the game in host's tests: it is mapped by the
//! probe, imports a console-style DLL that does not exist, uses thread-local storage on
//! threads it makes itself, and throws and catches across its own frames.

use std::cell::Cell;

#[link(name = "xtest", kind = "raw-dylib")]
extern "system" {
    fn XTestAnswer(x: u32) -> u32;
    fn XTestMissing() -> u32;
}

thread_local! {
    static T: Cell<u64> = const { Cell::new(0x5eed_1234) };
}

fn main() {
    assert_eq!(unsafe { XTestAnswer(41) }, 42);
    assert_eq!(T.get(), 0x5eed_1234, "the TLS template on the entry thread");
    T.set(1);
    let (seen, caught) = std::thread::spawn(|| {
        let seen = T.get();
        T.set(2);
        (seen, std::panic::catch_unwind(|| panic!("testee: thrown on purpose")).is_err())
    }).join().unwrap();
    assert_eq!(seen, 0x5eed_1234, "the TLS template on a thread the testee made");
    assert!(caught);
    assert_eq!(T.get(), 1);
    println!("testee: exe {}", std::env::current_exe().unwrap().display());
    if std::env::var_os("TESTEE_MISSING").is_some() {
        unsafe { XTestMissing() };
    }
    println!("testee ok");
}
