//! The host's graphics card, by opt-in and for one process at a time.
//!
//! - **Opt-in.** Tests, the bench (`emit::bench`), the reference check and offline tools make
//!   their D3D12 device on the software adapter (WARP) unless `VICTORY_CARD=1` ([`allowed`]). A
//!   fault on WARP is an error in this process; on the card it resets the display driver, which
//!   removes every device on the adapter, a game run's too (four such resets on 2026-11-26 came
//!   from these tools).
//! - **One process at a time.** Whatever makes a device on the card, the game included, first
//!   takes the named mutex [`MUTEX`] without waiting ([`take`]). Held by another process, it is
//!   refused ("card busy"). The mutex is held by a thread of its own until the process ends, so
//!   no other thread's exit gives it up; a holder that died leaves it abandoned, which the next
//!   taker takes.

/// The card's mutex (this logon session's).
pub const MUTEX: &str = "Local\\VictoryCard";

/// Set by a holder for worker processes it starts and waits for (`victory
/// warm`): they make their devices on the card under its hold.
pub const HELD: &str = "VICTORY_CARD_HELD";

/// `VICTORY_CARD=1`: tools and tests may use the card.
pub fn allowed() -> bool {
    std::env::var_os("VICTORY_CARD").is_some_and(|v| v == "1")
}

/// Takes the card for this process ([`MUTEX`]): `Err("card busy …")` when another process holds
/// it. Once per process; later calls give the first answer.
#[cfg(windows)]
pub fn take() -> Result<(), String> {
    // A worker process of the holder (`victory warm`'s, started with
    // [`HELD`] set): the card is its parent's.
    if std::env::var_os(HELD).is_some_and(|v| v == "1") {
        return Ok(());
    }
    static TAKEN: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();
    TAKEN.get_or_init(|| hold(MUTEX, None).map(|_| ())).clone()
}

/// Holds the mutex `name` on a thread of its own: whether it was abandoned by a holder that
/// died. With `until`, the thread lets it go when the sender goes (`release`: released, else
/// abandoned by the thread's end; tests); without, it is held until the process ends.
#[cfg(windows)]
fn hold(name: &str, until: Option<(std::sync::mpsc::Receiver<()>, bool)>) -> Result<bool, String> {
    use crate::win32::{CloseHandle, WAIT_ABANDONED, WAIT_OBJECT_0};
    use crate::win32::{CreateMutexW, ReleaseMutex, WaitForSingleObject};
    let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("card mutex".into())
        .spawn(move || {
            // SAFETY: a named mutex of our own; the handle is closed only on this thread.
            unsafe {
                let h = CreateMutexW(std::ptr::null(), 0, wide.as_ptr());
                if h.is_null() {
                    let _ = tx.send(Err(format!("card mutex {}: CreateMutexW failed ({})", String::from_utf16_lossy(&wide[..wide.len() - 1]), std::io::Error::last_os_error())));
                    return;
                }
                match WaitForSingleObject(h, 0) {
                    WAIT_OBJECT_0 => {
                        let _ = tx.send(Ok(false));
                    }
                    WAIT_ABANDONED => {
                        let _ = tx.send(Ok(true));
                    }
                    _ => {
                        CloseHandle(h);
                        let _ = tx.send(Err("card busy: another process holds the card (Local\\VictoryCard); run one card user at a time".into()));
                        return;
                    }
                }
                match until {
                    Some((stop, release)) => {
                        let _ = stop.recv();
                        if release {
                            ReleaseMutex(h);
                        }
                        CloseHandle(h);
                    }
                    None => loop {
                        std::thread::park();
                    },
                }
            }
        })
        .map_err(|e| format!("card mutex: no thread ({e})"))?;
    rx.recv().map_err(|_| "card mutex: its thread ended".to_string())?
}

#[cfg(all(test, windows))]
mod tests {
    /// A held card is refused to another holder, given back when released, and taken when its
    /// holder ends without releasing it. (A name of the test's own: the card's
    /// mutex is not touched.)
    #[test]
    fn the_card_has_one_holder_and_an_abandoned_hold_is_taken() {
        let name = format!("Local\\VictoryCardTest{}", std::process::id());
        let (stop, rx) = std::sync::mpsc::channel();
        assert_eq!(super::hold(&name, Some((rx, true))), Ok(false), "taken");
        let busy = super::hold(&name, None);
        assert!(busy.as_ref().is_err_and(|e| e.starts_with("card busy")), "{busy:?}");
        drop(stop);
        std::thread::sleep(std::time::Duration::from_millis(100));
        let (stop, rx) = std::sync::mpsc::channel();
        assert_eq!(super::hold(&name, Some((rx, false))), Ok(false), "taken again once released");
        drop(stop);
        std::thread::sleep(std::time::Duration::from_millis(100));
        let (stop, rx) = std::sync::mpsc::channel();
        // (abandoned where another handle kept the mutex alive; else made anew: taken either way)
        assert!(super::hold(&name, Some((rx, true))).is_ok(), "a holder that ended without letting go leaves the card takeable");
        drop(stop);
    }

    /// Without `VICTORY_CARD=1` a test that asks for the card (`Host::new(false)`,
    /// `Host::card()`) is told to skip, and WARP is still there.
    #[test]
    fn the_card_is_opt_in() {
        use crate::emit::host::Host;
        if super::allowed() {
            return eprintln!("VICTORY_CARD=1: not run");
        }
        assert!(Host::new(false).is_err_and(|e| e.starts_with("skipped")), "no card without the switch");
        assert!(Host::card().is_err_and(|e| e.starts_with("skipped")));
        let host = Host::new(true);
        if host.is_err() {
            if std::env::var_os("VICTORY_TEST_NEED_DEVICE").is_some_and(|v| v == "1") {
                panic!("the_card_is_opt_in: no WARP device (VICTORY_TEST_NEED_DEVICE=1)");
            }
            eprintln!("skipped: the_card_is_opt_in: no WARP device");
        }
        if let Ok(host) = host {
            use windows::Win32::Graphics::Dxgi::*;
            // SAFETY: plain DXGI queries.
            let flags = unsafe {
                let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
                factory.EnumAdapterByLuid::<IDXGIAdapter1>(host.device.GetAdapterLuid()).unwrap().GetDesc1().unwrap().Flags
            };
            assert_ne!(flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32, 0, "the software adapter");
        }
    }
}
