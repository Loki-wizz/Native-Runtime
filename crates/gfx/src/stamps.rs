//! Card time per submission, for lane A's meter (PLAN 17.2): each of the game's executes on a
//! direct or compute queue is bracketed by two timestamps of ours; once the submission's fence
//! value has passed, the difference goes to `host::meter::card`.

use windows::core::{Interface, Result};
use windows::Win32::Graphics::Direct3D12::*;

/// Submissions in flight that can be timed at once per queue (more go untimed, counted).
const SLOTS: usize = 64;

pub(crate) static TIMED: host::Counter = host::Counter::new("gfx: submissions timed on the card");
static UNTIMED: host::Counter = host::Counter::new("gfx: submissions not timed (every timestamp slot in flight)");

struct Slot {
    alloc: ID3D12CommandAllocator,
    begin: ID3D12GraphicsCommandList,
    end: ID3D12GraphicsCommandList,
    /// The queue's fence value this slot's submission signals (0: free).
    value: u64,
}

pub(crate) struct Stamps {
    heap: ID3D12QueryHeap,
    _readback: ID3D12Resource,
    times: *const u64,
    /// Milliseconds per tick.
    ms: f64,
    slots: Vec<Slot>,
    /// The slot the last `bracket` handed out, waiting for its value.
    open: Option<usize>,
}
unsafe impl Send for Stamps {}

impl Stamps {
    /// Timestamps for a queue (None for a copy queue, which may not have them).
    pub(crate) fn make(dev: &ID3D12Device, q: &ID3D12CommandQueue) -> Result<Option<Stamps>> {
        let ty = unsafe { q.GetDesc() }.Type;
        // `VICTORY_STAMPS=0`: no card-time bracket (for isolating a failure).
        if (ty != D3D12_COMMAND_LIST_TYPE_DIRECT && ty != D3D12_COMMAND_LIST_TYPE_COMPUTE) || std::env::var("VICTORY_STAMPS").as_deref() == Ok("0") {
            return Ok(None);
        }
        let mut heap: Option<ID3D12QueryHeap> = None;
        unsafe { dev.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2 * SLOTS as u32, NodeMask: 0 }, &mut heap) }?;
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 16 * SLOTS as u64, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
        };
        let mut rb: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb) }?;
        let rb = rb.unwrap();
        let mut times = std::ptr::null_mut();
        unsafe { rb.Map(0, None, Some(&mut times)) }?;
        let mut slots = Vec::with_capacity(SLOTS);
        for k in 0..SLOTS {
            let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(ty) }?;
            let list = |end: &str| -> Result<ID3D12GraphicsCommandList> {
                let l: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, ty, &alloc, None) }?;
                crate::name_object(&l.cast()?, &format!("timing {end} {k}"));
                unsafe { l.Close() }?;
                Ok(l)
            };
            slots.push(Slot { begin: list("begin")?, end: list("end")?, alloc, value: 0 });
        }
        let ms = 1e3 / unsafe { q.GetTimestampFrequency() }? as f64;
        Ok(Some(Stamps { heap: heap.unwrap(), _readback: rb, times: times as *const u64, ms, slots, open: None }))
    }

    /// Report every timed submission whose value `completed` has reached.
    pub(crate) fn collect(&mut self, completed: u64) {
        for (i, s) in self.slots.iter_mut().enumerate() {
            if s.value != 0 && s.value <= completed {
                let (t0, t1) = unsafe { (*self.times.add(2 * i), *self.times.add(2 * i + 1)) };
                host::meter::card(t1.saturating_sub(t0) as f64 * self.ms, false);
                TIMED.hit();
                s.value = 0;
            }
        }
    }

    /// The two lists to run before and after the game's (None: every slot is in flight).
    pub(crate) fn bracket(&mut self) -> Option<(*mut std::ffi::c_void, *mut std::ffi::c_void)> {
        let Some(i) = self.slots.iter().position(|s| s.value == 0) else {
            UNTIMED.hit();
            return None;
        };
        let s = &self.slots[i];
        let q = i as u32 * 2;
        let ok = unsafe {
            s.alloc.Reset().is_ok()
                && s.begin.Reset(&s.alloc, None).is_ok()
                && {
                    s.begin.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, q);
                    s.begin.Close().is_ok()
                }
                && s.end.Reset(&s.alloc, None).is_ok()
                && {
                    s.end.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, q + 1);
                    s.end.ResolveQueryData(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, q, 2, &self._readback, 8 * q as u64);
                    s.end.Close().is_ok()
                }
        };
        if !ok {
            UNTIMED.hit();
            return None;
        }
        self.open = Some(i);
        Some((s.begin.as_raw(), s.end.as_raw()))
    }

    /// The submission `bracket` timed signals `value`.
    pub(crate) fn submitted(&mut self, value: u64) {
        if let Some(i) = self.open.take() {
            self.slots[i].value = value;
        }
    }
}
