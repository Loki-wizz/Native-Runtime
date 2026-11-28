//! The present (PLAN section 6): a flip-model swap chain on the game's own window, made at the
//! first present at the presented surface's size. A present is one pass that copies the given
//! rectangle of the given plane into the swap chain's buffer, then the flip. Pacing is the swap
//! chain's frame-latency wait, answered at the game's own frame-wait method.

use std::ffi::c_void;
use std::sync::atomic::{AtomicIsize, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::Mutex;

use windows::core::{Interface, HRESULT};
use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, WaitForSingleObjectEx, INFINITE};

use crate::typed;

static WINDOW: AtomicIsize = AtomicIsize::new(0);
static WAITABLE: AtomicUsize = AtomicUsize::new(0);
static TOKEN: AtomicU64 = AtomicU64::new(0);

pub(crate) fn set_window(w: HWND) {
    WINDOW.store(w.0 as isize, Relaxed);
}
#[cfg(test)]
pub(crate) fn window() -> HWND {
    HWND(WINDOW.load(Relaxed) as *mut c_void)
}

pub static PRESENTS: host::Counter = host::Counter::new("gfx: presents");
static EARLY_WAITS: host::Counter = host::Counter::new("gfx: frame waits before the first present (answered at once)");
static EMPTY_PRESENTS: host::Counter = host::Counter::new("gfx: presents of no plane (nothing shown)");
static FRAME_STATS: host::Counter = host::Counter::new("gfx: frame statistics asked (answered with none)");

const BUFFERS: u32 = 3;

pub(crate) struct Presenter {
    pub(crate) swap: IDXGISwapChain3,
    queue: *mut c_void,
    ring: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList, u64)>,
    pub(crate) fence: ID3D12Fence,
    event: HANDLE,
    pub(crate) next: u64,
    shown: (u32, u32),
}
unsafe impl Send for Presenter {}

pub(crate) static PRESENTER: Mutex<Option<Presenter>> = Mutex::new(None);

/// The swap chain's format for a presented surface: flip model takes four formats; an sRGB
/// surface is copied into its plain twin (same bytes).
fn swap_format(f: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match f {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB | DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8A8_TYPELESS => DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_R10G10B10A2_UNORM | DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

fn make_presenter(queue: *mut c_void, surface: &D3D12_RESOURCE_DESC) -> windows::core::Result<Presenter> {
    let hwnd = HWND(WINDOW.load(Relaxed) as *mut c_void);
    if hwnd.0.is_null() {
        host::stop!("gfx: a present with no window: none was on the thread that made the device");
    }
    let Some(format) = swap_format(surface.Format) else {
        host::log!("gfx: presented surface format {}", surface.Format.0);
        host::stop!("gfx: a present of a surface format the flip model cannot show");
    };
    unsafe {
        let q = typed::<ID3D12CommandQueue>(queue);
        let mut dev: Option<ID3D12Device> = None;
        q.GetDevice(&mut dev)?;
        let dev = dev.unwrap();
        let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: surface.Width as u32,
            Height: surface.Height,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: BUFFERS,
            Scaling: DXGI_SCALING_STRETCH,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: DXGI_ALPHA_MODE_IGNORE,
            Flags: DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0 as u32,
            ..Default::default()
        };
        let swap: IDXGISwapChain3 = factory.CreateSwapChainForHwnd(q, hwnd, &desc, None, None)?.cast()?;
        let _ = factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
        WAITABLE.store(swap.GetFrameLatencyWaitableObject().0 as usize, Release);
        let mut ring = Vec::new();
        for _ in 0..BUFFERS {
            let a: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let l: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None)?;
            l.Close()?;
            crate::name_object(&l.cast()?, &format!("present copy {}", ring.len()));
            ring.push((a, l, 0));
        }
        let fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        host::log!("gfx: swap chain {}x{} format {} on window {:?}, {BUFFERS} buffers", desc.Width, desc.Height, format.0, hwnd.0);
        Ok(Presenter { swap, queue, ring, fence, event, next: 0, shown: (desc.Width, desc.Height) })
    }
}

/// The presented surface moved between `from` and `to` with an enhanced barrier (all of it, the
/// copy's sync and access on the copy side).
fn src_barrier(list: &ID3D12GraphicsCommandList, src: &ID3D12Resource, from: D3D12_BARRIER_LAYOUT, to: D3D12_BARRIER_LAYOUT) -> windows::core::Result<()> {
    let copy = |l: D3D12_BARRIER_LAYOUT| l == D3D12_BARRIER_LAYOUT_COPY_SOURCE;
    let b = [D3D12_TEXTURE_BARRIER {
        SyncBefore: if copy(from) { D3D12_BARRIER_SYNC_COPY } else { D3D12_BARRIER_SYNC_ALL },
        SyncAfter: if copy(to) { D3D12_BARRIER_SYNC_COPY } else { D3D12_BARRIER_SYNC_ALL },
        AccessBefore: if copy(from) { D3D12_BARRIER_ACCESS_COPY_SOURCE } else { D3D12_BARRIER_ACCESS_COMMON },
        AccessAfter: if copy(to) { D3D12_BARRIER_ACCESS_COPY_SOURCE } else { D3D12_BARRIER_ACCESS_COMMON },
        LayoutBefore: from,
        LayoutAfter: to,
        pResource: std::mem::ManuallyDrop::new(Some(src.clone())),
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: u32::MAX, ..Default::default() },
        Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
    }];
    let g = [D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_TEXTURE, NumBarriers: 1, Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: b.as_ptr() } }];
    unsafe { list.cast::<ID3D12GraphicsCommandList7>()?.Barrier(&g) };
    drop(b.into_iter().map(|b| std::mem::ManuallyDrop::into_inner(b.pResource)).collect::<Vec<_>>());
    Ok(())
}

fn transition(res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(res) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

// exe: X-124
/// One plane of the console's present, as the game fills it (0x48 bytes each).
#[repr(C)]
struct Plane {
    token: u64,
    resource_count: u32,
    resources: *const *mut c_void,
    source_rects: *const RECT,
    dest_placement: *const c_void,
    color_space: u32,
}

// exe: X-124
/// Queue slot 32: (plane count, planes, parameters).
pub(crate) unsafe extern "system" fn present(queue: *mut c_void, n: u32, planes: *const u8, _params: *const c_void) -> HRESULT {
    let _ours = crate::ours();
    if n == 0 {
        EMPTY_PRESENTS.hit();
        return S_OK;
    }
    if n > 1 {
        host::stop!("gfx: a present of two planes: the compose pass is not written");
    }
    let p = unsafe { &*(planes as *const Plane) };
    let surface = unsafe { *p.resources };
    let res = unsafe { typed::<ID3D12Resource>(surface) };
    let desc = unsafe { res.GetDesc() };
    let rect = if p.source_rects.is_null() {
        RECT { left: 0, top: 0, right: desc.Width as i32, bottom: desc.Height as i32 }
    } else {
        unsafe { *p.source_rects }
    };
    if PRESENTS.hit() == 1 {
        host::log!("gfx: first present: {n} plane, {} resource, rect {},{} {}x{}, surface {}x{} format {}, color space {}",
            p.resource_count, rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top, desc.Width, desc.Height, desc.Format.0, p.color_space);
    }
    // Behind a held submit (a gate, list slot 74) the present follows it on the queue's worker,
    // with what it needs copied out of the game's call; the game's call returns at once.
    if crate::queued_work(queue) {
        let (q, s) = (queue as usize, surface as usize);
        DEFERRED_PRESENTS.hit();
        crate::in_order(queue, false, move || {
            let hr = present_now(q as *mut c_void, s as *mut c_void, rect);
            if hr.is_err() {
                host::log!("gfx: a present on the queue worker failed {hr:?}");
            }
        });
        return S_OK;
    }
    present_now(queue, surface, rect)
}

static DEFERRED_PRESENTS: host::Counter = host::Counter::new("gfx: presents kept in order behind a held submit (on the queue worker)");

fn present_now(queue: *mut c_void, surface: *mut c_void, rect: RECT) -> HRESULT {
    let res = unsafe { typed::<ID3D12Resource>(surface) };
    let desc = unsafe { res.GetDesc() };
    let mut guard = PRESENTER.lock().unwrap();
    if guard.is_none() {
        match make_presenter(queue, &desc) {
            Ok(pr) => *guard = Some(pr),
            Err(e) => {
                host::log!("gfx: swap chain failed: {e}");
                return e.code();
            }
        }
    }
    let pr = guard.as_mut().unwrap();
    if pr.queue != queue {
        host::stop!("gfx: a present on a second queue: the swap chain is on the first");
    }
    let layout = crate::texture_layout(surface).unwrap_or(0);
    unsafe { show(pr, res, rect, layout) }.unwrap_or_else(|e| e.code())
}

unsafe fn show(pr: &mut Presenter, src: &ID3D12Resource, rect: RECT, layout: u32) -> windows::core::Result<HRESULT> {
    unsafe {
        let slot = (pr.next % BUFFERS as u64) as usize;
        let (alloc, list, done_at) = &pr.ring[slot];
        if pr.fence.GetCompletedValue() < *done_at {
            pr.fence.SetEventOnCompletion(*done_at, pr.event)?;
            WaitForSingleObject(pr.event, INFINITE);
        }
        let back: ID3D12Resource = pr.swap.GetBuffer(pr.swap.GetCurrentBackBufferIndex())?;
        alloc.Reset()?;
        list.Reset(alloc, None)?;
        // ponytail: the game's surface is taken to be in the common state at its present (theory; the debug layer checks).
        // The surface's layout is the one gfx last put it in (COMMON: the legacy states interoperate).
        let enhanced = layout != 0;
        if enhanced {
            src_barrier(list, src, D3D12_BARRIER_LAYOUT(layout as i32), D3D12_BARRIER_LAYOUT_COPY_SOURCE)?;
            list.ResourceBarrier(&[transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST)]);
        } else {
            list.ResourceBarrier(&[transition(src, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE), transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST)]);
        }
        let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&back), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        let from = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(src), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        let bx = D3D12_BOX { left: rect.left as u32, top: rect.top as u32, front: 0, right: rect.right as u32, bottom: rect.bottom as u32, back: 1 };
        list.CopyTextureRegion(&dst, 0, 0, 0, &from, Some(&bx));
        if enhanced {
            src_barrier(list, src, D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT(layout as i32))?;
            list.ResourceBarrier(&[transition(&back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT)]);
        } else {
            list.ResourceBarrier(&[transition(src, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON), transition(&back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT)]);
        }
        list.Close()?;
        let q = typed::<ID3D12CommandQueue>(pr.queue);
        // Diag `VICTORY_PRESENT_COPY=0`: the copy into the swap chain is left out (the present itself
        // still goes): a card hang bisected between the present and the game's lists.
        let copy_off = cfg!(debug_assertions) && std::env::var("VICTORY_PRESENT_COPY").as_deref() == Ok("0");
        if !crate::lists_left_out() && !copy_off {
            q.ExecuteCommandLists(&[Some(list.cast()?)]);
        }
        // The system scales the shown part of the buffer to the window.
        let shown = ((rect.right - rect.left) as u32, (rect.bottom - rect.top) as u32);
        if shown != pr.shown {
            pr.swap.SetSourceSize(shown.0, shown.1)?;
            pr.shown = shown;
        }
        let hr = pr.swap.Present(1, DXGI_PRESENT(0));
        host::meter::present();
        crate::programs::frame_done();
        crate::viewcache::frame_done();
        crate::textures::frame();
        pr.next += 1;
        q.Signal(&pr.fence, pr.next)?;
        pr.ring[slot].2 = pr.next;
        if hr.is_err() {
            host::log!("gfx: Present failed {hr:?}");
        }
        Ok(hr)
    }
}

// exe: C-01#12
/// Device slot 78: (output, interval length in microseconds, intervals per frame, flags).
/// Recorded and logged; the frame rate is the game's own (PLAN section 6).
pub(crate) unsafe extern "system" fn set_frame_interval(_dev: *mut c_void, _output: *mut c_void, length_us: u32, period: u32, flags: u32) -> HRESULT {
    let _ours = crate::ours();
    host::log!("gfx: frame interval {length_us} us, period {period}, flags {flags:#x}");
    S_OK
}

// exe: X-119, C-01#12
/// Device slot 79: (event type, offset in microseconds, output, flags). Logged.
pub(crate) unsafe extern "system" fn schedule_frame_event(_dev: *mut c_void, ty: u32, offset_us: u32, _output: *mut c_void, flags: u32) -> HRESULT {
    let _ours = crate::ours();
    host::log!("gfx: frame event {ty} scheduled at {offset_us} us, flags {flags:#x}");
    S_OK
}

// exe: X-123
/// Device slot 80: (event type, timeout in ms, output, flags, token out). The game asks with a
/// zero timeout only for the next frame's token, and waits with a timeout before it presents:
/// that wait is the swap chain's frame-latency wait.
pub(crate) unsafe extern "system" fn wait_frame_event(_dev: *mut c_void, _ty: u32, timeout_ms: u32, _output: *mut c_void, _flags: u32, token: *mut u64) -> HRESULT {
    let _ours = crate::ours();
    if timeout_ms != 0 {
        let h = WAITABLE.load(Acquire);
        if h == 0 {
            EARLY_WAITS.hit();
        } else {
            let r = unsafe { WaitForSingleObjectEx(HANDLE(h as *mut c_void), timeout_ms, true) };
            if r == WAIT_TIMEOUT {
                return HRESULT::from_win32(WAIT_TIMEOUT.0);
            }
        }
    }
    if !token.is_null() {
        unsafe { *token = TOKEN.fetch_add(1, Relaxed) + 1 };
    }
    S_OK
}

// exe: C-01#13
/// Device slot 81: (token, kinds, count in/out, records). No statistics yet: count 0, counted.
pub(crate) unsafe extern "system" fn frame_statistics(_dev: *mut c_void, _token: u64, _kinds: u32, count: *mut u32, _out: *mut c_void) -> HRESULT {
    let _ours = crate::ours();
    FRAME_STATS.hit();
    if !count.is_null() {
        unsafe { *count = 0 };
    }
    S_OK
}
