//! The pool live: `mem`'s map events and `gfx`'s uses of GPU-window addresses drive one
//! `Pool`, DirectStorage completions mark arrivals, and `D3dCard` makes the card copies.
//! Registered once, from `exports()`.

use std::collections::HashMap;
use std::sync::{Mutex, Once};

use crate::card::D3dCard;
use crate::card::Job;
use crate::pool::{Card, Pool, View, TILE};

struct Live {
    pool: Pool,
    cpu: u64,
    gpu: u64,
    window: u64,
    card: Option<D3dCard>,
    /// Range ids by (address, length, a texture's): a range is one bound span or one texture
    /// level's (or tail's) bytes.
    ids: HashMap<(u64, u64, bool), u64>,
    /// Textures described before the device, described when it comes.
    early: Vec<(u64, windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1)>,
    /// The last id given (ids are never given twice: the table shrinks).
    next_id: u64,
}

static LIVE: Mutex<Option<Live>> = Mutex::new(None);

/// The wire lock, taken with the taker's site recorded. A waiter spins a moment, then blocks
/// (gate4v: waiters spun with yields for up to 2 s, a core each, 18 to 24 cores busy in the
/// loading screen). A watcher logs a hold past 2 s with its site and thread, once per hold (the
/// card hang where threads wait on this lock, lane C, gate2c). Time waited and held is counted
/// a second (the meter's line) and held by site at the run's end (`write_holds`).
macro_rules! wire_lock {
    () => {
        WireGuard::take(concat!(file!(), ":", line!()))
    };
}

/// The holder: site, thread, since when, and the hold's number.
static HOLDER: Mutex<(&'static str, u32, Option<std::time::Instant>, u64)> = Mutex::new(("", 0, None, 0));
static WAITING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static LONG_WAITS: host::Counter = host::Counter::new("stream: holds of the wire lock past 2 s while others waited");
/// Held time by site: (takes, nanoseconds held, nanoseconds others waited to take it there).
static HOLDS: Mutex<Vec<(&'static str, u64, u64, u64)>> = Mutex::new(Vec::new());

struct WireGuard(std::sync::MutexGuard<'static, Option<Live>>, &'static str, std::time::Instant);

impl WireGuard {
    fn take(site: &'static str) -> WireGuard {
        static WATCH: Once = Once::new();
        WATCH.call_once(|| {
            std::thread::spawn(watch);
        });
        let start = std::time::Instant::now();
        let mut g = None;
        for _ in 0..64 {
            match LIVE.try_lock() {
                Ok(x) => g = Some(x),
                Err(std::sync::TryLockError::Poisoned(e)) => g = Some(e.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => {
                    std::hint::spin_loop();
                    continue;
                }
            }
            break;
        }
        let g = g.unwrap_or_else(|| {
            WAITING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let g = LIVE.lock().unwrap_or_else(|e| e.into_inner());
            WAITING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            g
        });
        let now = std::time::Instant::now();
        let waited = (now - start).as_nanos() as u64;
        host::meter::count("stream: wire lock waited, microseconds", waited / 1000, false);
        {
            let mut h = HOLDER.lock().unwrap_or_else(|e| e.into_inner());
            let n = h.3 + 1;
            *h = (site, unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }, Some(now), n);
        }
        if waited > 0 {
            let mut hs = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
            match hs.iter_mut().find(|x| x.0 == site) {
                Some(x) => x.3 += waited,
                None => hs.push((site, 0, 0, waited)),
            }
        }
        WireGuard(g, site, now)
    }
}

impl Drop for WireGuard {
    fn drop(&mut self) {
        let held = self.2.elapsed().as_nanos() as u64;
        HOLDER.lock().unwrap_or_else(|e| e.into_inner()).2 = None;
        host::meter::count("stream: wire lock held, microseconds", held / 1000, false);
        let mut hs = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
        match hs.iter_mut().find(|x| x.0 == self.1) {
            Some(x) => {
                x.1 += 1;
                x.2 += held;
            }
            None => hs.push((self.1, 1, held, 0)),
        }
    }
}

/// The watcher: a hold past 2 s with others waiting is logged once, with its site and thread.
fn watch() {
    let mut told = 0;
    loop {
        std::thread::sleep(std::time::Duration::from_millis(250));
        let (site, t, since, n) = *HOLDER.lock().unwrap_or_else(|e| e.into_inner());
        let waiting = WAITING.load(std::sync::atomic::Ordering::Relaxed);
        if let Some(since) = since.filter(|s| s.elapsed() > std::time::Duration::from_secs(2) && n != told && waiting > 0) {
            told = n;
            LONG_WAITS.hit();
            host::log!("stream: the wire lock held {:.1} s from {site} by thread {t}, {waiting} waiting", since.elapsed().as_secs_f64());
        }
    }
}

/// The wire lock's holds by site at the run's end, most time held first.
fn write_holds() {
    let Ok(mut hs) = HOLDS.try_lock().map(|h| h.clone()) else { return };
    hs.sort_by_key(|x| std::cmp::Reverse(x.2));
    for (site, n, held, waited) in hs.iter().take(12) {
        host::log!("stream: wire lock at {site}: {n} takes, held {:.0} ms, others waited {:.0} ms to take it there", *held as f64 / 1e6, *waited as f64 / 1e6);
    }
}

impl std::ops::Deref for WireGuard {
    type Target = Option<Live>;
    fn deref(&self) -> &Option<Live> {
        &self.0
    }
}

impl std::ops::DerefMut for WireGuard {
    fn deref_mut(&mut self) -> &mut Option<Live> {
        &mut self.0
    }
}
static START: Once = Once::new();

static NO_CARD: host::Counter = host::Counter::new("stream: card sends before the device (dropped)");
static PAGES_SENT: host::Counter = host::Counter::new("stream: graphics pages fully arrived and sent to the card (the card reads only its copies from then on)");
static ARRIVED_OUTSIDE: host::Counter = host::Counter::new("stream: bytes arrived outside the pool's windows");

/// Tells mem the pool's figures for the loader's budget word: system pages held, and bytes
/// stream has copied to the card.
/// Ranges of dropped textures leave the pool and the id table.
fn forget(l: &mut Live) {
    let Some(c) = l.card.as_mut() else { return };
    let gone: std::collections::HashSet<u64> = c.take_forgotten().into_iter().collect();
    if gone.is_empty() {
        return;
    }
    for &id in &gone {
        l.pool.forget(id);
    }
    l.ids.retain(|_, id| !gone.contains(id) || c.has_range(*id));
}

fn report(l: &mut Live) {
    forget(l);
    if let Some(c) = l.card.as_mut() {
        for (range, gpu, len, ticket) in c.take_queued() {
            crate::dstorage::on_worker(Box::new(move || convert(range, gpu, len, ticket)));
        }
        for (tile, gen, page, lo, hi) in c.take_page_queue() {
            crate::dstorage::on_worker(Box::new(move || convert_page(tile, gen, page, lo, hi)));
        }
    }
    mem::set_streamed(l.pool.system_pages * TILE, l.card.as_ref().map_or(0, |c| c.on_card));
    // From here the card reads only its copies: a processor write to these pages is residue
    // (mem's census, VICTORY_MEM_RESIDUE=1).
    for page in l.pool.take_sent_pages() {
        PAGES_SENT.hit();
        mem::graphics_page_sent(page);
    }
}

/// A card that is not there yet: nothing is described before the device, so this only counts.
struct NoCard;

impl Card for NoCard {
    fn send(&mut self, _: u64, _: u64, _: &[u8]) {
        NO_CARD.hit();
    }
    fn free(&mut self, _: u64) {}
}

pub fn start() {
    START.call_once(|| {
        mem::on_pool(on_pool);
        gfx::on_console_size(console_size);
        gfx::on_processor_textures(texture_mapped, mapped_frame);
        gfx::on_texture_read_back(crate::readback::texture_read);
        // gfx's stall and removal reports name the copy queue's state; its bound-views log names
        // what stream filled behind each view (lane C).
        gfx::add_report(crate::card::copy_queue_report);
        gfx::set_fill_reporter(crate::card::fill_report);
        // The texture ledger with the run's other files: at exit, a stop, a crash, a stall.
        host::on_write(crate::ledger::write);
        host::on_write(write_holds);
        // Every DirectStorage request not finished, by queue (the game's load watchdog, X-695).
        host::on_write(crate::dstorage::write_pending);
        // At the game's load watchdog trap: its stalled entries walked to their records (X-697).
        host::on_trap(crate::watchdog::at_trap);
    });
}

/// The pool exists from the first event on, when both windows and the pages do.
fn live(g: &mut Option<Live>) -> Option<&mut Live> {
    if g.is_none() {
        let w = mem::pool_windows()?;
        host::log!("stream: pool windows: processor {:#x}, GPU {:#x}, {} GiB each, {} pages", w.cpu, w.gpu, w.window >> 30, w.pages);
        gfx::on_gpu_use(w.gpu as u64, (w.gpu + w.window) as u64, on_gpu_use);
        *g = Some(Live { pool: Pool::new(w.gpu as u64, w.window as u64, w.pages), cpu: w.cpu as u64, gpu: w.gpu as u64, window: w.window as u64, card: None, ids: HashMap::new(), early: Vec::new(), next_id: 0 });
    }
    let l = g.as_mut()?;
    if let Some(c) = l.card.as_mut() {
        c.settle();
    }
    if l.card.is_none() {
        if let Some(dev) = gfx::device() {
            match D3dCard::new(dev, gfx::wait_before_next_submits) {
                Ok(mut c) => {
                    if crate::card::window_on() {
                        if let Err(e) = c.make_window(l.gpu, l.window) {
                            host::log!("stream: the window buffer refused: {e}");
                            // Goes on with a card copy per range, as VICTORY_WINDOW_BUFFER=0.
                            host::stop!("stream: the streaming window's card buffer could not be made (VICTORY_WINDOW_BUFFER=0 keeps a copy per range)", ());
                        }
                    }
                    l.pool.refill(&at, &mut c);
                    l.card = Some(c);
                    for (va, d) in std::mem::take(&mut l.early) {
                        describe_texture(l, va, d);
                    }
                }
                Err(e) => host::log!("stream: the card's copy queue refused: {e}"),
            }
        }
    }
    Some(l)
}

fn on_pool(e: &mem::PoolEvent) {
    let mut g = wire_lock!();
    let Some(l) = live(&mut g) else { return };
    let view = |v: mem::PoolView| match v {
        mem::PoolView::Cpu => View::Cpu,
        mem::PoolView::Gpu => View::Gpu,
    };
    match (e, l.card.as_mut()) {
        (mem::PoolEvent::Mapped { view: v, tile, pages }, Some(c)) => l.pool.map(*tile, pages, view(*v), c),
        (mem::PoolEvent::Mapped { view: v, tile, pages }, None) => l.pool.map(*tile, pages, view(*v), &mut NoCard),
        (mem::PoolEvent::Unmapped { view: v, tile, n }, Some(c)) => l.pool.unmap(*tile, *n, view(*v), c),
        (mem::PoolEvent::Unmapped { view: v, tile, n }, None) => l.pool.unmap(*tile, *n, view(*v), &mut NoCard),
    }
    report(l);
}

/// The bytes of a GPU-window range are readable at their own address (mem maps the section
/// view there).
fn at(gpu: u64) -> *const u8 {
    gpu as *const u8
}

fn on_gpu_use(u: gfx::GpuUse) {
    match u {
        gfx::GpuUse::Buffer { va, len } => {
            let mut g = wire_lock!();
            let Some(l) = live(&mut g) else { return };
            let next = &mut l.next_id;
            let id = *l.ids.entry((va, len, false)).or_insert_with(|| {
                *next += 1;
                *next
            });
            match l.card.as_mut() {
                Some(c) => l.pool.describe(id, va, len, &at, c),
                None => l.pool.describe(id, va, len, &at, &mut NoCard),
            }
            report(l);
        }
        gfx::GpuUse::Texture { va, desc } => {
            let mut g = wire_lock!();
            let Some(l) = live(&mut g) else { return };
            describe_texture(l, va, desc);
        }
    }
}

static AT_ZERO: host::Counter = host::Counter::new("stream: texture views at address 0 (no texture: unbound on the console too; null views)");
static EARLY: host::Counter = host::Counter::new("stream: textures described before the device (described when it comes)");

/// A texture the game describes at `va`: its card texture made and its ranges given to the
/// pool (or, outside the window, made from the game's bytes). Before the device it is kept and
/// described when the card comes (audit B3).
fn describe_texture(l: &mut Live, va: u64, desc: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1) {
    let Some(c) = l.card.as_mut() else {
        EARLY.hit();
        l.early.push((va, desc));
        return;
    };
    // A view at address 0: no texture (the game makes some before their array is placed); the
    // console's T# reads nothing there either. Counted, in the ledger; gfx's view is null.
    if va == 0 {
        AT_ZERO.hit();
        crate::ledger::made(0, crate::ledger::Route::Unbound, crate::card::desc_tuple(&desc), 0, crate::ledger::Proof::None);
        return;
    }
    // Outside the window: a texture the game writes itself (gfx asks for any texture
    // view whose address has no texture home).
    if !(l.gpu..l.gpu + l.window).contains(&va) {
        c.texture_written(va, &desc);
        report(l);
        return;
    }
    let (ids, next) = (&mut l.ids, &mut l.next_id);
    let ranges = c.texture(va, &desc, &mut |gpu, len| {
        *ids.entry((gpu, len, true)).or_insert_with(|| {
            *next += 1;
            *next
        })
    });
    // A replaced texture's ranges go before the new ones are described (an id the new
    // texture took again is described afresh).
    forget(l);
    let Some(c) = l.card.as_mut() else { return };
    for (gpu, len, id) in ranges {
        l.pool.describe(id, gpu, len, &at, c);
    }
    report(l);
}

static SIZES: host::Counter = host::Counter::new("stream: texture sizes answered in the console layout (the game places textures by them)");

/// The bytes and alignment of a texture in the console layout, for gfx's answer to the
/// game's size questions (GetResourceAllocationInfo): the console's driver answers with this
/// size, and the game places textures by it. None for a texture gfx makes itself (render
/// target, depth, unordered access), a buffer, or a layout not read here (gfx then answers the
/// PC's size). Layout 0 reads as 4KB_S, as at a texture's description (counted there).
pub fn console_size(d: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1) -> Option<(u64, u64)> {
    if d.Flags.0 & 7 != 0 || d.Dimension.0 < 2 {
        return None;
    }
    let layout = if d.Layout.0 == 0 { 0x105 } else { d.Layout.0 as u32 };
    let s = crate::layout::console_size(d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0 as u32, layout, d.SampleDesc.Count)?;
    SIZES.hit();
    Some(s)
}

/// A queued send, on a stream worker: its objects made under the pool's lock, its bytes
/// converted without it, read through mem's own view of the pool's pages (which stays mapped
/// whatever the game unmaps meanwhile; a range unmapped or sent again is dropped at the finish),
/// then put on the copy queue under the lock.
fn convert(range: u64, gpu: u64, len: u64, ticket: u64) {
    let (mut job, pages): (Job, Vec<u32>) = {
        let mut g = wire_lock!();
        let Some(l) = live(&mut g) else { return };
        if !l.pool.complete(gpu, len) {
            return;
        }
        let (Some(pages), Some(c)) = (l.pool.pages_of(gpu, len), l.card.as_mut()) else { return };
        let Some(j) = c.begin(range, gpu, len, ticket) else { return };
        (j, pages)
    };
    let Some(src) = source(&pages, gpu, len) else {
        host::stub!("stream: a pool page with no view of mem's (send dropped)");
        return;
    };
    job.fill(&src);
    let mut g = wire_lock!();
    if let Some(c) = live(&mut g).and_then(|l| l.card.as_mut()) {
        c.finish(job);
    }
}

/// A queued window copy, on a stream worker: staging made under the lock, the page's bytes
/// copied in through mem's own view of the page without it, the copy recorded under it.
fn convert_page(tile: u32, gen: u64, page: u32, lo: u64, hi: u64) {
    let job = {
        let mut g = wire_lock!();
        live(&mut g).and_then(|l| l.card.as_mut()).and_then(|c| c.begin_page(tile, gen, lo, hi))
    };
    let Some(mut job) = job else { return };
    let Some(at) = mem::pool_page_number(page).and_then(mem::page_bytes) else {
        host::stub!("stream: a pool page with no view of mem's (window copy dropped)");
        return;
    };
    // SAFETY: mem's view of the whole 64 KiB page; `hi` is at most the page's end.
    job.fill(unsafe { std::slice::from_raw_parts(at.add(lo as usize), (hi - lo) as usize) });
    let mut g = wire_lock!();
    if let Some(c) = live(&mut g).and_then(|l| l.card.as_mut()) {
        c.finish_page(job);
    }
}

/// The `len` bytes of a range at GPU address `gpu` over pool pages `pages`, through mem's own
/// view of the section. The pages are in a row in the section most of the time (the game's
/// allocator hands out runs): read in place; else gathered.
fn source(pages: &[u32], gpu: u64, len: u64) -> Option<std::borrow::Cow<'static, [u8]>> {
    let at = pages.iter().map(|&p| mem::pool_page_number(p).and_then(mem::page_bytes)).collect::<Option<Vec<_>>>()?;
    let (off, len) = ((gpu % TILE) as usize, len as usize);
    if at.windows(2).all(|w| w[1] as usize == w[0] as usize + TILE as usize) {
        // SAFETY: mem's view covers the whole section and stays mapped; the pages are in a row.
        return Some(unsafe { std::slice::from_raw_parts(at[0].add(off), len) }.into());
    }
    Some(gather(&at, off, len).into())
}

fn gather(at: &[*mut u8], off: usize, len: usize) -> Vec<u8> {
    GATHERED.hit();
    let mut v = Vec::with_capacity(len);
    for (k, p) in at.iter().enumerate() {
        let lo = if k == 0 { off } else { 0 };
        let n = (TILE as usize - lo).min(len - v.len());
        // SAFETY: each pointer is a whole page of mem's view.
        v.extend_from_slice(unsafe { std::slice::from_raw_parts(p.add(lo), n) });
    }
    v
}

static GATHERED: host::Counter = host::Counter::new("stream: sends whose pages are not in a row in the section (gathered before converting)");

static XG_UNMATCHED: host::Counter = host::Counter::new("xg: copies into an address with no processor-written card texture (written before its view, or another address than the view's)");

/// The XG computer copied linear rows (`pitch` bytes apart, `plane` a plane of a volume) into
/// subresource `sub` of the texture at `base` (its +0x40 copy): a card texture of ours there
/// takes them as they are, with no console layout on the way; converted outside the lock.
/// False when there is none (the console bytes the copy also wrote are converted at its view).
///
/// # Safety
/// `src` holds every row of that level at those pitches, for the length of the call.
pub unsafe fn xg_rows(base: u64, sub: u32, src: *const u8, pitch: usize, plane: usize) -> bool {
    // Textures are keyed by their GPU address: an address in the pool's processor window is the
    // same bytes at the GPU window's offset (two windows, mem 091c61b).
    let (base, job) = {
        let mut g = wire_lock!();
        let Some(l) = live(&mut g) else { return false };
        let base = if l.cpu != l.gpu && (l.cpu..l.cpu + l.window).contains(&base) { base - l.cpu + l.gpu } else { base };
        let job = l.card.as_mut().and_then(|c| c.begin_rows(base, sub));
        // No texture of ours, but one gfx made itself at the address: the rows go onto it.
        // ponytail: converted under the lock (the textures seen are small); a worker if one is not.
        if job.is_none() {
            let gfx = mem::home(base).filter(|h| h.offset == 0 && unsafe { h.resource.GetDesc() }.Dimension != windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_BUFFER);
            if let (Some(c), Some(h)) = (l.card.as_mut(), gfx) {
                // SAFETY: the caller vouches for `src`.
                if unsafe { c.rows_into_gfx(base, &h.resource, sub, src, pitch, plane) } {
                    return true;
                }
            }
        }
        (base, job)
    };
    let Some(mut job) = job else {
        XG_UNMATCHED.hit();
        crate::card::note_fill(base, crate::card::XG_NO_TEXTURE, 0);
        // The first misses with mem's book of the address (lane B): a home of gfx's, the pool, or
        // nothing yet.
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
            host::log!("xg: a copy into {base:#x} subresource {sub} found no texture of stream's: {}", mem::describe(base as usize));
        }
        return false;
    };
    // SAFETY: the caller vouches for `src`.
    unsafe { job.fill_rows(src, pitch, plane) };
    let mut g = wire_lock!();
    if let Some(c) = live(&mut g).and_then(|l| l.card.as_mut()) {
        c.finish_rows(job);
    }
    true
}

/// The processor maps the texture at game address `va` (X-478): its console bytes are where the
/// game writes them (the pool's processor window for an address in the GPU window, the game's
/// own move; else the address itself), converted once a frame from now on.
fn texture_mapped(va: u64, res: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, d: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC) {
    let mut g = wire_lock!();
    let Some(l) = live(&mut g) else {
        host::stub!("stream: a texture mapped before the pool exists (not converted)");
        return;
    };
    let cpu = if (l.gpu..l.gpu + l.window).contains(&va) { va - l.gpu + l.cpu } else { va };
    let job = match l.card.as_mut() {
        Some(c) => c.texture_mapped(va, cpu, res, d),
        None => {
            host::stub!("stream: a texture mapped with no card (not converted)");
            None
        }
    };
    drop(g);
    fill_and_finish(job.into_iter().collect());
}

/// Once a frame (gfx, after a present; None: released ones dropped, nothing converted) and at a
/// texture's unmap (its address: converted).
fn mapped_frame(only: Option<u64>) {
    let jobs = {
        let mut g = wire_lock!();
        match live(&mut g).and_then(|l| l.card.as_mut()) {
            Some(c) => c.mapped_frame(only, &crate::bink::is_plane),
            None => return,
        }
    };
    fill_and_finish(jobs);
}

/// Whole-texture conversions begun under the lock: filled from the game's bytes without it (on
/// the calling thread: the console's card sees a processor write at once, so the game's next
/// submit must find it converted), then copied in under it.
fn fill_and_finish(jobs: Vec<(Job, u64, usize)>) {
    if jobs.is_empty() {
        return;
    }
    let filled: Vec<Job> = jobs
        .into_iter()
        .map(|(mut j, at, len)| {
            // SAFETY: checked readable at begin; the game's own bytes.
            j.fill(unsafe { std::slice::from_raw_parts(at as *const u8, len) });
            j
        })
        .collect();
    let mut g = wire_lock!();
    if let Some(c) = live(&mut g).and_then(|l| l.card.as_mut()) {
        for j in filled {
            c.finish_whole(j);
        }
    }
}

/// Bink decoded a frame into the planes at processor addresses `planes`: their textures are
/// converted, the lock held only to make the uploads and record the copies.
pub fn bink_decoded(planes: &[u64]) {
    let jobs = {
        let mut g = wire_lock!();
        match live(&mut g).and_then(|l| l.card.as_mut()) {
            Some(c) => c.begin_planes(planes),
            None => return,
        }
    };
    fill_and_finish(jobs);
}

/// A DirectStorage completion wrote `len` bytes at `va`.
pub fn arrived_at(va: u64, len: u64) {
    let mut g = wire_lock!();
    let Some(l) = live(&mut g) else { return };
    let base = if va >= l.cpu && va < l.cpu + l.window {
        l.cpu
    } else if va >= l.gpu && va < l.gpu + l.window {
        l.gpu
    } else {
        ARRIVED_OUTSIDE.add(len);
        return;
    };
    match l.card.as_mut() {
        Some(c) => l.pool.arrived_span(va - base, len, &at, c),
        None => l.pool.arrived_span(va - base, len, &at, &mut NoCard),
    }
    report(l);
}

/// A DirectStorage completion wrote `len` bytes into pages, by the game's page numbers, from
/// byte `off` of the first.
pub fn arrived_pages(pages: &[u64], off: u64, len: u64) {
    let idx: Vec<u32> = pages.iter().filter_map(|&p| mem::pool_page(p)).collect();
    let mut g = wire_lock!();
    let Some(l) = live(&mut g) else { return };
    match l.card.as_mut() {
        Some(c) => l.pool.arrived(&idx, off, len, &at, c),
        None => l.pool.arrived(&idx, off, len, &at, &mut NoCard),
    }
    report(l);
}

#[cfg(test)]
mod tests {
    /// A wait of over 2 s for the wire lock is logged with the holder's site; the waiter then
    /// gets the lock when the holder lets go.
    #[test]
    fn a_long_wait_for_the_wire_lock_names_its_holder() {
        let before = LONG_WAITS.get();
        let held = wire_lock!();
        let t = std::thread::spawn(|| {
            let _g = wire_lock!();
        });
        std::thread::sleep(std::time::Duration::from_millis(2700));
        assert_eq!(HOLDER.lock().unwrap().0.split(':').next(), Some(file!()), "the holder's site is recorded");
        assert!(WAITING.load(std::sync::atomic::Ordering::Relaxed) >= 1, "the waiter blocks");
        drop(held);
        t.join().unwrap();
        assert!(LONG_WAITS.get() > before, "the long wait was counted");
    }

    use super::*;
    use std::ffi::c_void;

    fn export(name: &str) -> *const c_void {
        mem::exports().iter().find(|e| e.name == name).unwrap_or_else(|| panic!("mem has no {name}")).addr
    }

    /// The whole chain on the processor, through mem's own answers to the game's calls: the
    /// pair and the pool's pages (the classes the game declares), a scatter map into the
    /// processor window and a map into the GPU window, a DirectStorage completion by page list,
    /// then a buffer bound there: the pool counts the pages, the bytes land in the game's
    /// pages, and the described range is sent (to the stand-in card: no device in this test).
    #[test]
    fn mem_events_page_list_completion_and_a_bind_reach_the_card_step() {
        type Alloc = extern "system" fn(usize, usize, u32, u64, u32) -> usize;
        type Pages = unsafe extern "system" fn(u64, *mut u64, *mut u64) -> i32;
        type Scatter = unsafe extern "system" fn(*const u64, usize, *const u64) -> i32;
        let (alloc, pages, scatter): (Alloc, Pages, Scatter) = unsafe {
            (
                std::mem::transmute(export("XMemVirtualAlloc")),
                std::mem::transmute(export("XMemAllocatePhysicalPages")),
                std::mem::transmute(export("XMemMapPhysicalPagesScatter")),
            )
        };
        start();
        // exe: X-74, X-76 (the pair's classes and the pool's page allocation), as mem answers them.
        let window = 1usize << 30;
        let cpu = alloc(0, window, 0x20402000, 0x21, 0x4);
        let gpu = alloc(0, window, 0x20402000, 0x3, 0x801);
        assert!(cpu != 0 && gpu != 0);
        let mut n = 4u64;
        let mut p = vec![0u64; 4];
        assert_eq!(unsafe { pages(0x380, &mut n, p.as_mut_ptr()) }, 1);
        let w = mem::pool_windows().expect("mem knows the pool");
        assert_eq!((w.cpu, w.gpu, w.pages), (cpu, gpu, 4));

        // A resource: tile 2 system (processor only), tiles 3-4 graphics (both windows).
        let vas: Vec<u64> = [2u64, 3, 4].iter().map(|t| (cpu + *t as usize * mem::PAGE) as u64).collect();
        assert_eq!(unsafe { scatter(vas.as_ptr(), 3, p[..3].as_ptr()) }, 1);
        assert!(mem::map_pages(gpu + 3 * mem::PAGE, &p[1..3]));
        {
            let g = wire_lock!();
            let l = g.as_ref().expect("the pool came alive at the first event");
            assert_eq!((l.pool.system_pages, l.pool.graphics_pages), (1, 2));
        }

        // A zlib request into pages p[1], p[2] by page list, from 0x100 into the first page.
        let data: Vec<u8> = (0..100_000u32).map(|i| (i * 13 >> 3) as u8).collect();
        let mut z = vec![0x78, 0x01];
        for (k, c) in data.chunks(65535).enumerate() {
            z.push(u8::from(k == 1));
            z.extend_from_slice(&(c.len() as u16).to_le_bytes());
            z.extend_from_slice(&(!(c.len() as u16)).to_le_bytes());
            z.extend_from_slice(c);
        }
        z.extend_from_slice(&host::inflate::adler32(&data).to_be_bytes());
        let list = [p[1], p[2]];
        let r = crate::dstorage::Request::to_page_list(1 | 1 << 21 | 1 << 22, list.as_ptr() as u64, 0x100, data.len() as u32, z.as_ptr() as u64, z.len() as u32);
        assert_eq!(crate::dstorage::run_now(&r), 0);
        let seen = unsafe { std::slice::from_raw_parts((cpu + 3 * mem::PAGE + 0x100) as *const u8, data.len()) };
        assert!(seen == &data[..], "the bytes are in the game's pages, at the processor window");
        let at_gpu = unsafe { std::slice::from_raw_parts((gpu + 3 * mem::PAGE + 0x100) as *const u8, data.len()) };
        assert!(at_gpu == &data[..], "and at the GPU window");

        // A bind of that range: arrived and described, so it goes to the card step once.
        let before = NO_CARD.get();
        on_gpu_use(gfx::GpuUse::Buffer { va: (gpu + 3 * mem::PAGE + 0x100) as u64, len: data.len() as u64 });
        on_gpu_use(gfx::GpuUse::Buffer { va: (gpu + 3 * mem::PAGE + 0x100) as u64, len: data.len() as u64 });
        assert_eq!(NO_CARD.get(), before + 1);
        // A worker reads the range through mem's own view of the pages, in a row or gathered.
        let va = (gpu + 3 * mem::PAGE + 0x100) as u64;
        let pages = wire_lock!().as_ref().unwrap().pool.pages_of(va, data.len() as u64).unwrap();
        assert_eq!(pages.len(), 2);
        assert!(source(&pages, va, data.len() as u64).unwrap()[..] == data[..], "the range through mem's view");
        let at: Vec<*mut u8> = pages.iter().map(|&p| mem::page_bytes(mem::pool_page_number(p).unwrap()).unwrap()).collect();
        assert!(gather(&at, 0x100, data.len()) == data, "and gathered page by page");
        // Leaving the GPU window turns the two graphics pages back into system pages.
        mem::unmap_pages(gpu + 3 * mem::PAGE, 2);
        let g = wire_lock!();
        assert_eq!((g.as_ref().unwrap().pool.system_pages, g.as_ref().unwrap().pool.graphics_pages), (3, 0));
    }
}
