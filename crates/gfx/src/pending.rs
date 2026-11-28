//! Texture views the game makes at a GPU address before a texture is there (slots 70, 71).
//!
//! The console's view is the address: a texture descriptor names memory, and the program reads
//! whatever the pages there hold when it runs, so a view made before stream has the texture reads
//! it once its pages arrive. A Direct3D 12 descriptor names a resource when it is made; a null one
//! reads zeros until the slot is written again. So each such null view is kept here, with what
//! the game asked, and made again over the texture once one is at its address: checked where every
//! draw's table entries pass (engine.rs `fill_holes`), once a present per entry. Any later write of
//! the slot (a view made there, or a copy into it) replaces it; a copy carries it.
// exe: X-334, X-335, X-336

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC;

/// What the game asked at slot 70 or 71: the description of what lies at the address, its
/// 40-byte view description followed by the u64 address, and which slot.
#[derive(Clone, Copy)]
pub(crate) struct Pending {
    pub res: D3D12_RESOURCE_DESC,
    pub view: [u64; 6],
    pub uav: bool,
    /// The present it was last checked at (u64::MAX: not yet).
    checked: u64,
}

impl Pending {
    pub fn addr(&self) -> u64 {
        self.view[5]
    }
}

static KEPT: Mutex<Option<HashMap<usize, Pending>>> = Mutex::new(None);
/// Entries kept now: the draws' walk skips the lock while it is 0.
static LIVE: AtomicUsize = AtomicUsize::new(0);
/// A bit per game slot (modulo its size) set where a view was ever kept: the draws' walk, the
/// view makers and the copies take the lock only there. Never cleared, and 4M bits over the
/// view table's 1.25M slots and the CPU-only heaps' handles: a bit set for nothing costs one
/// locked lookup.
// ponytail: bits never cleared; a count per bit if the lock shows in ours ms.
const MARKS: usize = 1 << 22;
static MARK: [AtomicU64; MARKS / 64] = [const { AtomicU64::new(0) }; MARKS / 64];
fn mark(game: usize) -> (&'static AtomicU64, u64) {
    let k = (game / 32) % MARKS;
    (&MARK[k / 64], 1 << (k % 64))
}
pub(crate) static MADE_NULL: host::Counter = host::Counter::new("gfx: texture views made null at an address with no texture yet, kept to be made again (slots 70, 71)");
pub(crate) static REMADE: host::Counter = host::Counter::new("gfx: texture views made again over the texture now at their address (null until it was there)");

fn with<R>(f: impl FnOnce(&mut HashMap<usize, Pending>) -> R) -> R {
    let mut g = KEPT.lock().unwrap();
    let m = g.get_or_insert_with(Default::default);
    let r = f(m);
    LIVE.store(m.len(), Relaxed);
    r
}

/// The null view just made at game handle `game` waits for a texture at its address.
pub(crate) fn keep(game: usize, res: D3D12_RESOURCE_DESC, view: [u64; 6], uav: bool) {
    MADE_NULL.hit();
    let (w, b) = mark(game);
    w.fetch_or(b, Relaxed);
    with(|m| m.insert(game, Pending { res, view, uav, checked: u64::MAX }));
}

/// A fresh write at `game` (a view made there): what was kept there is gone.
pub(crate) fn forget(game: usize) {
    let (w, b) = mark(game);
    if LIVE.load(Relaxed) != 0 && w.load(Relaxed) & b != 0 {
        with(|m| m.remove(&game));
    }
}

/// A descriptor copy `src` -> `dst`: the kept view goes with it, or `dst`'s is gone.
pub(crate) fn carry(dst: usize, src: usize) {
    let marked = |g: usize| {
        let (w, b) = mark(g);
        w.load(Relaxed) & b != 0
    };
    if LIVE.load(Relaxed) != 0 && (marked(src) || marked(dst)) {
        with(|m| match m.get(&src).copied() {
            Some(p) => {
                let (w, b) = mark(dst);
                w.fetch_or(b, Relaxed);
                m.insert(dst, p)
            }
            None => m.remove(&dst),
        });
    }
}

/// The view kept at `game`, if it was not checked at present `now` (marked checked).
pub(crate) fn due(game: usize, now: u64) -> Option<Pending> {
    let (w, b) = mark(game);
    if LIVE.load(Relaxed) == 0 || w.load(Relaxed) & b == 0 {
        return None;
    }
    with(|m| {
        let p = m.get_mut(&game)?;
        (p.checked != now).then(|| {
            p.checked = now;
            *p
        })
    })
}

/// Whether a view is kept at `game`.
#[cfg(test)]
pub(crate) fn kept(game: usize) -> bool {
    LIVE.load(Relaxed) != 0 && with(|m| m.contains_key(&game))
}
