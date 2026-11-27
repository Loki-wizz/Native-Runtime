//! The streaming pool's two windows, as lane E's `stream` sees them: map and unmap events per
//! window in tiles and pool page indices, built from mem's own map events.
//!
//! The windows are the pair the boot makes (a processor-only page window and a GPU window of
//! the same size, made one after the other, exe: X-74); the pool is the one physical-page
//! allocation with flags 0x380 (exe: X-76).

use std::sync::{Mutex, RwLock};

use crate::pages::PAGE;
use crate::MapEvent;

/// Flags of the streaming pool's physical-page allocation (exe: X-76).
pub(crate) const POOL_PAGE_FLAGS: u64 = 0x380;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolWindows {
    /// The processor window's base.
    pub cpu: usize,
    /// The GPU window's base (the game's GPU addresses of the pool's resources).
    pub gpu: usize,
    /// Each window's size.
    pub window: usize,
    /// The pool's section (`mem::section`).
    pub section: usize,
    /// The pool's pages.
    pub pages: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolView {
    Cpu,
    Gpu,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PoolEvent {
    /// Tiles `tile..` of `view` now show pool pages `pages` (indices in the pool).
    Mapped { view: PoolView, tile: u32, pages: Vec<u32> },
    /// `n` tiles from `tile` of `view` show no page any more.
    Unmapped { view: PoolView, tile: u32, n: u32 },
}

#[derive(Default)]
struct Known {
    /// The last processor-only page window made, waiting for its GPU twin.
    cpu: Option<(usize, usize)>,
    pair: Option<(usize, usize, usize)>,
    pool: Option<(usize, u32)>,
}

static KNOWN: Mutex<Option<Known>> = Mutex::new(None);
static LISTENERS: RwLock<Vec<fn(&PoolEvent)>> = RwLock::new(Vec::new());
static FOREIGN: host::Counter = host::Counter::new("mem: pages of another allocation mapped in the streaming windows");
static POOL_EVENTS: host::Counter = host::Counter::new("mem: streaming pool events");

/// Called for every region mem makes.
pub(crate) fn region_made(what: &str, base: usize, size: usize) {
    let mut g = KNOWN.lock().unwrap();
    let k = g.get_or_insert_with(Default::default);
    match what {
        "processor-only page window" => k.cpu = Some((base, size)),
        "streaming GPU window" => match k.cpu.take() {
            Some((c, s)) if s == size => k.pair = Some((c, base, size)),
            _ => host::log!("mem: a streaming GPU window with no processor-only twin of its size"),
        },
        _ => {}
    }
}

/// Called for every physical-page allocation.
pub(crate) fn pages_made(flags: u64, section: usize, count: u64) {
    if flags == POOL_PAGE_FLAGS {
        KNOWN.lock().unwrap().get_or_insert_with(Default::default).pool = Some((section, count as u32));
    }
}

/// The streaming pool's two windows, once the pair and the pool both exist.
pub fn pool_windows() -> Option<PoolWindows> {
    let g = KNOWN.lock().unwrap();
    let k = g.as_ref()?;
    let ((cpu, gpu, window), (section, pages)) = (k.pair?, k.pool?);
    Some(PoolWindows { cpu, gpu, window, section, pages })
}

/// Call `f` for every map and unmap in the streaming pool's windows, outside mem's lock.
pub fn on_pool(f: fn(&PoolEvent)) {
    LISTENERS.write().unwrap().push(f);
}

/// A game page number to its index in the streaming pool.
pub fn pool_page(page: u64) -> Option<u32> {
    let w = pool_windows()?;
    let (sec, off) = crate::page_of(page)?;
    (sec == w.section).then(|| (off / PAGE as u64) as u32)
}

/// The game page number of the streaming pool's page `index` (the inverse of `pool_page`), for
/// calls that name pool pages by index (copy-queue page mappings): map it with `mem::map_pages`.
pub fn pool_page_number(index: u32) -> Option<u64> {
    let w = pool_windows()?;
    crate::state().pages.page_number(w.section, index as u64)
}

/// mem's map events to pool events.
pub(crate) fn translate(ev: &[MapEvent]) {
    let l = LISTENERS.read().unwrap();
    if l.is_empty() {
        return;
    }
    let Some(w) = pool_windows() else { return };
    let view_of = |va: usize| {
        if va >= w.cpu && va < w.cpu + w.window {
            Some((PoolView::Cpu, ((va - w.cpu) / PAGE) as u32))
        } else if va >= w.gpu && va < w.gpu + w.window {
            Some((PoolView::Gpu, ((va - w.gpu) / PAGE) as u32))
        } else {
            None
        }
    };
    for e in ev {
        let p = match *e {
            MapEvent::Mapped { va, len, section, offset } => {
                let Some((view, tile)) = view_of(va) else { continue };
                if section != w.section {
                    FOREIGN.hit();
                    continue;
                }
                let first = (offset / PAGE as u64) as u32;
                PoolEvent::Mapped { view, tile, pages: (first..first + (len / PAGE) as u32).collect() }
            }
            MapEvent::Unmapped { va, len } => {
                let Some((view, tile)) = view_of(va) else { continue };
                PoolEvent::Unmapped { view, tile, n: (len / PAGE) as u32 }
            }
        };
        POOL_EVENTS.hit();
        for f in l.iter() {
            f(&p);
        }
    }
}
