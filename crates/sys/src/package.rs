//! XPackage, written new from the GDK's public documentation, in its PC form: the game folder
//! is the whole install, every chunk is there, and nothing ever downloads. XPackageIsPackaged
//! answers yes, as the old layer did on its road into the world (runtime.rs, VICTORY_PACKAGED;
//! 0: no); the queries behind it answer as a complete install, so the answers agree whichever
//! way that goes. Runtime
//! interface af406016/0b9d556e (exe: read by lane B, to be validated (B-11):
//! scratch\port\exe\answers\B-11-shapes.md; slots 3, 5 and 9 also by the game's own calls).

use crate::asyncs::{self, Block, E_INVALIDARG, S_OK};

const E_NOT_SUFFICIENT_BUFFER: i32 = 0x8007_007Au32 as i32;

/// This install's package identifier: the title id in hex, as the old layer gave it on its road
/// into the world (33 bytes at most, as the GDK).
fn identifier() -> String {
    format!("{:08X}", crate::runtime::title().unwrap_or(0))
}

/// The install's size: the bytes in the game folder, counted once (the old layer's progress).
fn install_bytes() -> u64 {
    fn size(dir: &std::path::Path) -> u64 {
        std::fs::read_dir(dir).map_or(0, |rd| rd.flatten().map(|e| match e.metadata() {
            Ok(m) if m.is_dir() => size(&e.path()),
            Ok(m) => m.len(),
            Err(_) => 0,
        }).sum())
    }
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| size(&host::paths::game_dir()).max(1))
}

unsafe fn put<T>(out: *mut T, v: T) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    out.write(v);
    S_OK
}

static TOKEN: u8 = 0;
fn token() -> usize {
    &TOKEN as *const u8 as usize
}

// Slot 3: XPackageGetCurrentProcessPackageIdentifier(size, buffer).
pub(crate) unsafe extern "system" fn current_identifier(_this: usize, size: usize, buf: *mut u8) -> i32 {
    let s = identifier();
    if buf.is_null() || size < s.len() + 1 {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    std::ptr::copy_nonoverlapping(s.as_ptr(), buf, s.len());
    *buf.add(s.len()) = 0;
    S_OK
}
// Slot 5: XPackageCreateInstallationMonitor(id, selector count, selectors, interval ms, queue,
// out monitor).
pub(crate) unsafe extern "system" fn create_monitor(_this: usize, _id: *const i8, _n: u32, _sel: usize, _ms: u32, _queue: usize, out: *mut usize) -> i32 {
    put(out, token())
}
// Slot 6: XPackageCloseInstallationMonitorHandle(monitor); slot 26: XPackageCloseMountHandle(mount).
pub(crate) unsafe extern "system" fn close(_this: usize, _h: usize) {}

/// XPackageInstallationProgress: totalBytes, installedBytes, launchBytes (u64), launchable,
/// completed (bool).
#[repr(C)]
pub(crate) struct Progress {
    total: u64,
    installed: u64,
    launch: u64,
    launchable: bool,
    completed: bool,
}
// Slot 7: XPackageGetInstallationProgress(monitor, out progress): complete.
pub(crate) unsafe extern "system" fn progress(_this: usize, _m: usize, out: *mut Progress) {
    let n = install_bytes();
    put(out, Progress { total: n, installed: n, launch: n, launchable: true, completed: true });
}
// Slot 9: XPackageRegisterInstallationProgressChanged(monitor, ctx, callback, out token): it is
// already complete, so the callback is kept and never called.
pub(crate) unsafe extern "system" fn register_progress(_this: usize, _m: usize, _ctx: usize, _cb: usize, out: *mut u64) -> i32 {
    put(out, 1)
}
// Slot 12: XPackageFindChunkAvailability(id, selector count, selectors, out availability):
// Ready (0).
pub(crate) unsafe extern "system" fn chunk_availability(_this: usize, _id: *const i8, _n: u32, _sel: usize, out: *mut u32) -> i32 {
    put(out, 0)
}
// Slot 14: XPackageChangeChunkInstallOrder(id, selector count, selectors); slot 19 (called once a
// chunk is Ready: the uninstall of the chunks asked for, inferred): nothing to change.
pub(crate) unsafe extern "system" fn chunks_noop(_this: usize, _id: *const i8, _n: u32, _sel: usize) -> i32 {
    S_OK
}
static INSTALL: u8 = 0;
// Slot 16: XPackageInstallChunksAsync(id, selector count, selectors, interval ms, suppress ui,
// block): they are installed.
pub(crate) unsafe extern "system" fn install_chunks_async(_this: usize, _id: *const i8, _n: u32, _sel: usize, _ms: u32, _quiet: bool, block: *mut Block) -> i32 {
    asyncs::finish(block, &INSTALL, S_OK, token().to_le_bytes().to_vec())
}
// Slot 17: XPackageInstallChunksResult(block, out monitor).
pub(crate) unsafe extern "system" fn install_chunks_result(_this: usize, block: *mut Block, out: *mut usize) -> i32 {
    let mut b = [0u8; 8];
    match asyncs::take(block, &INSTALL, &mut b) {
        S_OK => put(out, usize::from_le_bytes(b)),
        hr => hr,
    }
}
// Slot 18: XPackageEstimateDownloadSize(id, selector count, selectors, out bytes, out show ui):
// nothing to download.
pub(crate) unsafe extern "system" fn estimate_download(_this: usize, _id: *const i8, _n: u32, _sel: usize, bytes: *mut u64, ui: *mut bool) -> i32 {
    if !ui.is_null() {
        *ui = false;
    }
    put(bytes, 0)
}
static MOUNT: u8 = 0;
// Slot 37: XPackageMountWithUiAsync(id, block) (the game allocates the block, waits on it with
// XAsyncGetStatus, then takes slot 38): every package is the game folder, mounted as G:.
pub(crate) unsafe extern "system" fn mount_async(_this: usize, _id: *const i8, block: *mut Block) -> i32 {
    asyncs::finish(block, &MOUNT, S_OK, token().to_le_bytes().to_vec())
}
// Slot 38: XPackageMountWithUiResult(block, out mount).
pub(crate) unsafe extern "system" fn mount_result(_this: usize, block: *mut Block, out: *mut usize) -> i32 {
    let mut b = [0u8; 8];
    match asyncs::take(block, &MOUNT, &mut b) {
        S_OK => put(out, usize::from_le_bytes(b)),
        hr => hr,
    }
}
// Slot 25: XPackageGetMountPath(mount, size, path): G:\ (the host maps it to the game folder);
// the game strips a trailing separator and appends its own.
pub(crate) unsafe extern "system" fn mount_path(_this: usize, _m: usize, size: usize, out: *mut u8) -> i32 {
    let p = b"G:\\";
    if out.is_null() || size < p.len() + 1 {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    std::ptr::copy_nonoverlapping(p.as_ptr(), out, p.len());
    *out.add(p.len()) = 0;
    S_OK
}

// Slot 34 (package identifier) -> bool: false sends the game straight to its finished path (100%).
// The GDK's order puts XPackageUninstallPackage here: nothing is uninstalled (exe: read by lane B,
// to be validated (B-11)).
pub(crate) unsafe extern "system" fn uninstall_package(_this: usize, _id: *const i8) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packaged_unless_switched_off() {
        assert!(crate::runtime::packaged_from(None) && crate::runtime::packaged_from(Some("1")));
        assert!(!crate::runtime::packaged_from(Some("0")));
    }

    #[test]
    fn the_install_is_complete() {
        unsafe {
            let mut id = [0u8; 0x21];
            assert_eq!(current_identifier(0, id.len(), id.as_mut_ptr()), S_OK);
            assert!(id.contains(&0));
            let mut a = 9;
            assert_eq!(chunk_availability(0, id.as_ptr() as _, 1, 0, &mut a), S_OK);
            assert_eq!(a, 0, "Ready");
            let mut p = Progress { total: 0, installed: 0, launch: 0, launchable: false, completed: false };
            progress(0, 0, &mut p);
            assert!(p.completed && p.installed == p.total);
            let b = Box::leak(Box::new(Block { queue: 0, context: std::ptr::null_mut(), callback: None, internal: [0; 4] }));
            assert_eq!(mount_async(0, id.as_ptr() as _, b), S_OK);
            let mut m = 0;
            assert_eq!(mount_result(0, b, &mut m), S_OK);
            let mut path = [0u8; 0x100];
            assert_eq!(mount_path(0, m, path.len(), path.as_mut_ptr()), S_OK);
            assert_eq!(&path[..4], b"G:\\\0");
        }
    }
}
