//! One layout model for textures (lane S, round 3), as `states.rs` is for buffers: the layout
//! Direct3D 12's debug layer holds for each texture subresource, so every texture barrier gfx
//! sends names it.
//!
//! What the layer does with texture layouts (measured on WARP, lane S's round-3 hand-back): a
//! layout lasts across lists, ExecuteCommandLists and queues (no decay); each subresource has
//! its own; the layer checks a barrier's LayoutBefore against the layout the texture holds where
//! the list runs, in submission order (error 1334 at ExecuteCommandLists); a barrier out of the
//! undefined layout (a discard) is accepted whatever is held. A list is recorded before it is
//! submitted, and the game's lists are not recorded in their run order, so a list's first
//! barrier on a texture can only be checked at submit: each PC list keeps, per subresource it
//! touched, the layout its first barrier expects and the one its last leaves (`note`, from list
//! slot 146 after gfx's rewrites); inside the list, a barrier's before is the list's own last
//! layout there. At submit (`fixup`, from `sched::run`, in submission order across every queue)
//! the expectations are compared with the submitted layouts; where they differ a fix-up list of
//! the queue's type moves the texture first, then the list's last layouts become the submitted
//! ones. A layout the queue's type cannot name (a compute list cannot name the target, depth or
//! direct-queue layouts; a copy list only the common one) is not moved there: counted and named.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

const UNDEF: u32 = u32::MAX;

static LIST_BEFORE: host::Counter = host::Counter::new("gfx layouts: texture barriers sent from the layout their list left the texture in (not the game's before)");
static SPLIT: host::Counter = host::Counter::new("gfx layouts: texture barriers over subresources in different layouts sent one per subresource");
static FIXED: host::Counter = host::Counter::new("gfx layouts: texture subresources moved by a fix-up list at submit to the layout the next list's first barrier expects (error 1334's class)");
static FIXUPS: host::Counter = host::Counter::new("gfx layouts: fix-up lists put before a list at submit");
static CANNOT: host::Counter = host::Counter::new("gfx layouts: texture subresources a list expects in another layout that its queue's type cannot name (not moved: error 1334 stays)");

/// A texture's subresource shape: index = mip + slice * mips + plane * mips * slices.
#[derive(Clone, Copy)]
struct Shape {
    mips: u32,
    slices: u32,
    planes: u32,
}

impl Shape {
    fn of(real: usize) -> Shape {
        let raw = real as *mut c_void;
        let Some(r) = (unsafe { ID3D12Resource::from_raw_borrowed(&raw) }) else { return Shape { mips: 1, slices: 1, planes: 1 } };
        let d = unsafe { r.GetDesc() };
        let slices = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { d.DepthOrArraySize as u32 };
        Shape { mips: (d.MipLevels as u32).max(1), slices: slices.max(1), planes: planes(d.Format) }
    }
    fn count(&self) -> usize {
        (self.mips * self.slices * self.planes) as usize
    }
    /// The subresources a barrier's range words name (IndexOrFirstMipLevel | NumMipLevels << 32,
    /// FirstArraySlice | NumArraySlices << 32, FirstPlane | NumPlanes << 32).
    fn range(&self, w: [u64; 3]) -> Vec<usize> {
        let (first, mips_n) = (w[0] as u32, (w[0] >> 32) as u32);
        if first == u32::MAX {
            return (0..self.count()).collect();
        }
        if mips_n == 0 {
            return vec![first as usize].into_iter().filter(|&i| i < self.count()).collect();
        }
        // (A slice or plane count of 0 in a ranged barrier taken as one, as twin.rs does.)
        let (fs, ns) = (w[1] as u32, ((w[1] >> 32) as u32).max(1));
        let (fp, np) = (w[2] as u32, ((w[2] >> 32) as u32).max(1));
        let mut v = Vec::new();
        for p in fp..fp + np {
            for s in fs..fs + ns {
                for m in first..first + mips_n {
                    v.push((m + s * self.mips + p * self.mips * self.slices) as usize);
                }
            }
        }
        v.retain(|&i| i < self.count());
        v
    }
}

fn planes(f: DXGI_FORMAT) -> u32 {
    let mut info = D3D12_FEATURE_DATA_FORMAT_INFO { Format: f, PlaneCount: 0 };
    let ok = crate::device().is_some_and(|d| unsafe { d.CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, &mut info as *mut _ as *mut c_void, std::mem::size_of_val(&info) as u32) }.is_ok());
    if ok { (info.PlaneCount as u32).max(1) } else { 1 }
}

/// The submitted layouts, per real texture: its shape and each subresource's layout.
static SUBMITTED: Mutex<Option<HashMap<usize, (Shape, Vec<u32>)>>> = Mutex::new(None);

/// Per PC list: the textures it touched, per subresource (first expected, last left). A first of
/// UNDEF is a discard (any layout).
#[allow(clippy::type_complexity)]
static LISTS: Mutex<Option<HashMap<usize, Vec<(usize, Vec<(Option<u32>, Option<u32>)>)>>>> = Mutex::new(None);

fn entry<'a>(m: &'a mut HashMap<usize, (Shape, Vec<u32>)>, real: usize, made: u32) -> &'a mut (Shape, Vec<u32>) {
    m.entry(real).or_insert_with(|| {
        let s = Shape::of(real);
        (s, vec![made; s.count()])
    })
}

/// Texture `real` was made in layout `layout` (a new texture at that address: its old layouts gone).
pub(crate) fn made(real: *mut c_void, layout: u32) {
    let s = Shape::of(real as usize);
    SUBMITTED.lock().unwrap().get_or_insert_with(Default::default).insert(real as usize, (s, vec![layout; s.count()]));
}

/// PC list `pc` starts recording: its record is new.
pub(crate) fn begin(pc: *mut c_void) {
    if let Some(m) = LISTS.lock().unwrap().as_mut() {
        m.remove(&(pc as usize));
    }
}

/// A texture barrier as gfx sends it on PC list `pc` (`made`: the layout the game object was made
/// in, for a texture not seen yet): the barrier's subresource words and before-layouts to send,
/// one entry for the whole range or one per subresource where the list left them in different
/// layouts.
pub(crate) fn note(pc: *mut c_void, real: *mut c_void, made: u32, sub: [u64; 3], before: u32, after: u32) -> Vec<([u64; 3], u32)> {
    let shape = {
        let mut g = SUBMITTED.lock().unwrap();
        entry(g.get_or_insert_with(Default::default), real as usize, made).0
    };
    let idx = shape.range(sub);
    let mut g = LISTS.lock().unwrap();
    let list = g.get_or_insert_with(Default::default).entry(pc as usize).or_default();
    let k = match list.iter().position(|t| t.0 == real as usize) {
        Some(k) => k,
        None => {
            list.push((real as usize, vec![(None, None); shape.count()]));
            list.len() - 1
        }
    };
    let subs = &mut list[k].1;
    // Where the list left each subresource, else the game's before (checked at submit).
    let held: Vec<u32> = idx.iter().map(|&i| if before == UNDEF { UNDEF } else { subs[i].1.unwrap_or(before) }).collect();
    for &i in &idx {
        if subs[i].1.is_none() {
            subs[i].0 = Some(before);
        }
        subs[i].1 = Some(after);
    }
    match held.first() {
        None => vec![(sub, before)],
        Some(&h) if held.iter().all(|&x| x == h) => {
            if h != before {
                LIST_BEFORE.hit();
            }
            vec![(sub, h)]
        }
        _ => {
            SPLIT.hit();
            idx.iter().zip(held).map(|(&i, h)| ([i as u64, 0, 0], h)).collect()
        }
    }
}

/// The layout texture `real` is in where game list `list` is now (its own last barrier on
/// subresource 0, else the submitted layout); None: not seen.
pub(crate) fn at(list: *mut c_void, real: *mut c_void) -> Option<u32> {
    let pc = crate::real_of(list) as usize;
    let here = LISTS.lock().unwrap().as_ref().and_then(|m| m.get(&pc)).and_then(|l| l.iter().find(|t| t.0 == real as usize)).and_then(|t| t.1.first()?.1);
    here.or_else(|| submitted(real))
}

/// The submitted layout of texture `real`'s subresource 0 (None: not seen).
pub(crate) fn submitted(real: *mut c_void) -> Option<u32> {
    SUBMITTED.lock().unwrap().as_ref()?.get(&(real as usize)).and_then(|t| t.1.first().copied())
}

/// Whether a list of type `ty` may name layout `l` (measured on WARP for compute and copy lists:
/// lane S's round-3 probes 40-131; the direct list's from the layout names).
fn legal(ty: D3D12_COMMAND_LIST_TYPE, l: u32) -> bool {
    if l == UNDEF {
        return true;
    }
    match ty {
        D3D12_COMMAND_LIST_TYPE_DIRECT => l <= 11 || (18..=23).contains(&l),
        D3D12_COMMAND_LIST_TYPE_COMPUTE => [0, 1, 3, 6, 7, 8].contains(&l) || (24..=29).contains(&l),
        D3D12_COMMAND_LIST_TYPE_COPY => l == 0,
        _ => false,
    }
}

/// Fix-up lists: (type, allocator, list, the queue fence and value after which it is free).
#[allow(clippy::type_complexity)]
static POOL: Mutex<Vec<(i32, ID3D12CommandAllocator, ID3D12GraphicsCommandList7, Option<(ID3D12Fence, u64)>)>> = Mutex::new(Vec::new());

/// At submit, before PC list `pc` goes to a queue of type `ty` whose fence reaches `done` after
/// this submission: a closed fix-up list moving the textures `pc` expects elsewhere, if any; the
/// submitted layouts then become those `pc` leaves.
pub(crate) fn fixup(ty: D3D12_COMMAND_LIST_TYPE, pc: *mut c_void, done: (&ID3D12Fence, u64)) -> Option<*mut c_void> {
    let rec = LISTS.lock().unwrap().as_ref().and_then(|m| m.get(&(pc as usize)).cloned())?;
    let mut moves: Vec<(usize, usize, u32, u32)> = Vec::new();
    {
        let mut g = SUBMITTED.lock().unwrap();
        let m = g.get_or_insert_with(Default::default);
        for (real, subs) in &rec {
            let t = entry(m, *real, D3D12_BARRIER_LAYOUT_COMMON.0 as u32);
            for (i, (first, last)) in subs.iter().enumerate() {
                let Some(have) = t.1.get_mut(i) else { continue };
                if let Some(f) = *first {
                    if f != UNDEF && f != *have {
                        if *have == UNDEF || legal(ty, *have) && legal(ty, f) && crate::layout_access(*have).is_some() {
                            moves.push((*real, i, *have, f));
                        } else if CANNOT.hit() <= 16 {
                            host::log!("gfx layouts: PC list {} (type {}) expects texture {real:#x} subresource {i} in layout {f}, held in {have}: its type cannot name that", crate::object_name(pc), ty.0);
                        }
                    }
                }
                if let Some(l) = *last {
                    *have = l;
                }
            }
        }
    }
    if moves.is_empty() {
        return None;
    }
    FIXED.add(moves.len() as u64);
    FIXUPS.hit();
    let es: Vec<D3D12_TEXTURE_BARRIER> = moves
        .iter()
        .map(|&(real, i, have, f)| {
            let raw = real as *mut c_void;
            let access = |l: u32| if l == UNDEF { D3D12_BARRIER_ACCESS_NO_ACCESS } else { crate::layout_access(l).unwrap_or(D3D12_BARRIER_ACCESS_COMMON) };
            D3D12_TEXTURE_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: access(have),
                AccessAfter: access(f),
                LayoutBefore: D3D12_BARRIER_LAYOUT(have as i32),
                LayoutAfter: D3D12_BARRIER_LAYOUT(f as i32),
                pResource: std::mem::ManuallyDrop::new(unsafe { ID3D12Resource::from_raw_borrowed(&raw) }.cloned()),
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: i as u32, ..Default::default() },
                Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
            }
        })
        .collect();
    let list = recording(ty, done)?;
    unsafe { list.Barrier(&[D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_TEXTURE, NumBarriers: es.len() as u32, Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: es.as_ptr() } }]) };
    for mut e in es {
        unsafe { std::mem::ManuallyDrop::drop(&mut e.pResource) };
    }
    if let Err(e) = unsafe { list.Close() } {
        host::log!("gfx layouts: a fix-up list's close failed: {e}");
        return None;
    }
    Some(list.as_raw())
}

/// A fix-up list of type `ty` recording: a pooled one the card is done with, or a new one; it is
/// taken again only after `done`.
fn recording(ty: D3D12_COMMAND_LIST_TYPE, done: (&ID3D12Fence, u64)) -> Option<ID3D12GraphicsCommandList7> {
    let mut pool = POOL.lock().unwrap();
    let free = pool.iter().position(|p| p.0 == ty.0 && p.3.as_ref().is_none_or(|(f, v)| unsafe { f.GetCompletedValue() } >= *v));
    let k = match free {
        Some(k) => {
            let (_, a, l, _) = &pool[k];
            if let Err(e) = unsafe { a.Reset() }.and_then(|_| unsafe { l.Reset(a, None) }) {
                host::log!("gfx layouts: a fix-up list's reset failed: {e}");
                return None;
            }
            k
        }
        None => {
            let dev = crate::device()?;
            let made = unsafe { dev.CreateCommandAllocator::<ID3D12CommandAllocator>(ty) }.and_then(|a| unsafe { dev.CreateCommandList::<_, _, ID3D12GraphicsCommandList7>(0, ty, &a, None) }.map(|l| (a, l)));
            let (a, l) = match made {
                Ok(x) => x,
                Err(e) => {
                    host::log!("gfx layouts: a fix-up list could not be made: {e}");
                    return None;
                }
            };
            if let Ok(o) = l.cast::<ID3D12Object>() {
                crate::name_object(&o, &format!("layout fix-up list {} type {}", pool.len(), ty.0));
            }
            pool.push((ty.0, a, l, None));
            pool.len() - 1
        }
    };
    pool[k].3 = Some((done.0.clone(), done.1));
    Some(pool[k].2.clone())
}

/// Counters for the tests: [list befores, splits, subresources fixed, fix-up lists, cannot].
#[cfg(test)]
pub(crate) fn counts() -> [u64; 5] {
    [LIST_BEFORE.get(), SPLIT.get(), FIXED.get(), FIXUPS.get(), CANNOT.get()]
}
