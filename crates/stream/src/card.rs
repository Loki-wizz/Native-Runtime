//! The card side of the pool: a range's bytes copied once into a card buffer, which then is
//! the range's home (`mem::set_home`), so every later use of its game GPU address reads the
//! card copy. The upload runs on a copy queue of our own; its fence and value go to `wait`
//! (gfx's wait before the next submit on every queue, agreed with lane C), so no list of the
//! game reads the copy before it is there and nothing on the processor waits. Upload buffers and
//! freed card buffers are kept until the copy queue has passed them.

use std::collections::{HashMap, VecDeque};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::pool::Card;

static SENT: host::Counter = host::Counter::new("stream: ranges copied to the card");
static SENT_BYTES: host::Counter = host::Counter::new("stream: bytes copied to the card");
static FREED: host::Counter = host::Counter::new("stream: card copies freed");
static FAILED: host::Counter = host::Counter::new("stream: card copies refused by Direct3D 12");

/// One submission's own objects, reused once the queue has passed its fence value.
struct Slot {
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    /// Released when the slot is reused: the upload buffer and card buffers freed meanwhile.
    held: Vec<ID3D12Resource>,
    value: u64,
}

pub struct D3dCard {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// Every queue that runs the game's lists waits for (fence, value) before its next lists.
    wait: fn(&ID3D12Fence, u64),
    value: u64,
    slots: VecDeque<Slot>,
    /// Card copies by range id: (game GPU address, length, buffer).
    copies: HashMap<u64, (u64, u64, ID3D12Resource)>,
    /// Freed copies waiting for the next submission's fence.
    dropped: Vec<ID3D12Resource>,
    /// Bytes of the copies held (what stream has on the card).
    pub on_card: u64,
}

// SAFETY: Direct3D 12 devices, queues and resources may be used from any thread; the card is
// used under the pool's lock.
unsafe impl Send for D3dCard {}

fn buffer(device: &ID3D12Device, heap: D3D12_HEAP_TYPE, len: u64, state: D3D12_RESOURCE_STATES) -> windows::core::Result<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r)? };
    Ok(r.unwrap())
}

impl D3dCard {
    pub fn new(device: ID3D12Device, wait: fn(&ID3D12Fence, u64)) -> windows::core::Result<D3dCard> {
        let queue = unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })? };
        let fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        Ok(D3dCard { device, queue, fence, wait, value: 0, slots: VecDeque::new(), copies: HashMap::new(), dropped: Vec::new(), on_card: 0 })
    }

    /// A slot whose last submission the queue has passed, or a new one.
    fn slot(&mut self) -> windows::core::Result<Slot> {
        let done = unsafe { self.fence.GetCompletedValue() };
        if self.slots.front().is_some_and(|s| s.value <= done) {
            let mut s = self.slots.pop_front().unwrap();
            s.held.clear();
            unsafe {
                s.alloc.Reset()?;
                s.list.Reset(&s.alloc, None)?;
            }
            return Ok(s);
        }
        let alloc: ID3D12CommandAllocator = unsafe { self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)? };
        let list: ID3D12GraphicsCommandList = unsafe { self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc, None)? };
        Ok(Slot { alloc, list, held: Vec::new(), value: 0 })
    }

    fn upload(&mut self, gpu: u64, bytes: &[u8]) -> windows::core::Result<ID3D12Resource> {
        let len = bytes.len() as u64;
        let dst = buffer(&self.device, D3D12_HEAP_TYPE_DEFAULT, len, D3D12_RESOURCE_STATE_COMMON)?;
        let src = buffer(&self.device, D3D12_HEAP_TYPE_UPLOAD, len, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        unsafe {
            let mut p = std::ptr::null_mut();
            src.Map(0, None, Some(&mut p))?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>(), bytes.len());
            src.Unmap(0, None);
        }
        let mut s = self.slot()?;
        unsafe {
            // A buffer in the common state is promoted to a copy destination by the copy and
            // decays back to common when the submission ends, ready for any queue to read.
            s.list.CopyBufferRegion(&dst, 0, &src, 0, len);
            s.list.Close()?;
            self.queue.ExecuteCommandLists(&[Some(s.list.cast::<ID3D12CommandList>()?)]);
            self.value += 1;
            self.queue.Signal(&self.fence, self.value)?;
        }
        (self.wait)(&self.fence, self.value);
        s.value = self.value;
        s.held.push(src);
        s.held.append(&mut self.dropped);
        self.slots.push_back(s);
        mem::set_home(gpu as usize, bytes.len(), &dst, 0);
        Ok(dst)
    }

    /// The card copy of a range, if it has one (tests and the scorecard).
    pub fn copy_of(&self, range: u64) -> Option<&ID3D12Resource> {
        self.copies.get(&range).map(|c| &c.2)
    }

    /// The queue has passed everything submitted so far.
    pub fn idle(&self) -> bool {
        unsafe { self.fence.GetCompletedValue() >= self.value }
    }
}

impl Card for D3dCard {
    fn send(&mut self, range: u64, gpu: u64, bytes: &[u8]) {
        self.free(range);
        match self.upload(gpu, bytes) {
            Ok(dst) => {
                SENT.hit();
                SENT_BYTES.add(bytes.len() as u64);
                self.copies.insert(range, (gpu, bytes.len() as u64, dst));
                self.on_card += bytes.len() as u64;
            }
            Err(e) => {
                FAILED.hit();
                host::log!("stream: a card copy of {} bytes at {gpu:#x} refused: {e}", bytes.len());
            }
        }
    }

    fn free(&mut self, range: u64) {
        if let Some((gpu, len, buf)) = self.copies.remove(&range) {
            FREED.hit();
            self.on_card -= len;
            mem::clear_home(gpu as usize, len as usize);
            // The game may still have lists in flight that read it: keep it to the next fence.
            self.dropped.push(buf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    /// On the software renderer: a range's bytes reach a card buffer, which becomes its home;
    /// freeing clears the home. Read back through a copy to a read-back buffer.
    #[test]
    fn a_range_lands_on_the_card_and_becomes_its_home() {
        let device = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let warp: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        static WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let mut card = D3dCard::new(device.clone(), |_, v| WAITS.store(v, std::sync::atomic::Ordering::Relaxed)).unwrap();
        let bytes: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
        let va = 0x7_1234_0000u64;
        card.send(7, va, &bytes);
        let copy = card.copy_of(7).unwrap().clone();
        let home = mem::home(va + 100).unwrap();
        assert_eq!((home.resource.as_raw(), home.offset), (copy.as_raw(), 100));
        assert_eq!(WAITS.load(std::sync::atomic::Ordering::Relaxed), 1, "the upload's fence value went to the waiter");

        // Read the card copy back.
        let back = buffer(&device, D3D12_HEAP_TYPE_READBACK, bytes.len() as u64, D3D12_RESOURCE_STATE_COPY_DEST).unwrap();
        let s = card.slot().unwrap();
        unsafe {
            s.list.CopyBufferRegion(&back, 0, &copy, 0, bytes.len() as u64);
            s.list.Close().unwrap();
            card.queue.ExecuteCommandLists(&[Some(s.list.cast::<ID3D12CommandList>().unwrap())]);
            card.value += 1;
            card.queue.Signal(&card.fence, card.value).unwrap();
        }
        let t = std::time::Instant::now();
        while !card.idle() {
            assert!(t.elapsed().as_secs() < 20);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        unsafe {
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).unwrap();
            assert!(std::slice::from_raw_parts(p.cast::<u8>(), bytes.len()) == &bytes[..]);
            back.Unmap(0, None);
        }
        // A second send replaces the copy; a free clears the home.
        card.send(7, va, &bytes[..1000]);
        assert_ne!(card.copy_of(7).unwrap().as_raw(), copy.as_raw());
        assert_eq!(card.on_card, 1000);
        card.free(7);
        assert!(card.copy_of(7).is_none());
        assert_eq!(card.on_card, 0);
        mem::clear_home(0, 0);
    }
}
