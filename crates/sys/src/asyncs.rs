//! XAsync, written new from the GDK's public documentation: a call is an async block the
//! caller owns ({queue, context, completion routine, system area}) and a provider that does the
//! work (ops begin, do work, get result, cancel, cleanup). The game reaches it through runtime
//! interface 073b7dcb, slots 3-11 (exe: forwarders read, A-05; the order is the GDK's XAsync
//! functions, as the argument shapes show). Completion routines run on the block's queue's
//! completion port (the process queue when it has none).
//!
//! The runtime's own async calls (XUser, XGameSave) finish at once through `finish`, their
//! result kept here until the game takes it with the call's Result function.

use super::c_void;
use crate::tasks::{self, Item, COMPLETION, WORK};
use std::collections::HashMap;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

#[repr(C)]
pub(crate) struct Block {
    pub queue: usize,
    pub context: *mut c_void,
    pub callback: Option<unsafe extern "system" fn(*mut Block)>,
    pub internal: [usize; 4],
}

#[repr(C)]
pub(crate) struct ProviderData {
    pub block: *mut Block,
    pub buffer_size: usize,
    pub buffer: *mut c_void,
    pub context: *mut c_void,
}

pub(crate) type Provider = unsafe extern "system" fn(u32, *const ProviderData) -> i32;
type Work = unsafe extern "system" fn(*mut Block) -> i32;

const BEGIN: u32 = 0;
const DO_WORK: u32 = 1;
const GET_RESULT: u32 = 2;
const CANCEL: u32 = 3;
const CLEANUP: u32 = 4;

pub(crate) const S_OK: i32 = 0;
pub(crate) const E_PENDING: i32 = 0x8000_000Au32 as i32;
pub(crate) const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const E_ABORT: i32 = 0x8000_4004u32 as i32;
const E_NOT_SUFFICIENT_BUFFER: i32 = 0x8007_007Au32 as i32;

#[derive(Clone)]
enum Source {
    /// A provider (the game's, or `run`'s): (provider, its context).
    Provider(Provider, usize),
    /// Ours: the result bytes.
    Ours(Vec<u8>),
}

struct Call {
    source: Source,
    identity: usize,
    status: i32,
    size: usize,
}

static CALLS: Mutex<Option<HashMap<usize, Call>>> = Mutex::new(None);
static DONE: Condvar = Condvar::new();
static BEGUN: host::Counter = host::Counter::new("sys: async calls begun");

fn with<R>(f: impl FnOnce(&mut HashMap<usize, Call>) -> R) -> R {
    f(CALLS.lock().unwrap().get_or_insert_with(HashMap::new))
}

unsafe fn call(p: Provider, op: u32, block: *mut Block, ctx: usize, size: usize, buf: *mut c_void) -> i32 {
    let d = ProviderData { block, buffer_size: size, buffer: buf, context: ctx as *mut c_void };
    p(op, &d)
}

fn start(block: *mut Block, source: Source, identity: usize) {
    BEGUN.hit();
    with(|c| c.insert(block as usize, Call { source, identity, status: E_PENDING, size: 0 }));
}

/// Finish one of the runtime's own async calls now: `result` is what its Result returns.
pub(crate) unsafe fn finish(block: *mut Block, identity: *const u8, hr: i32, result: Vec<u8>) -> i32 {
    if block.is_null() {
        return E_INVALIDARG;
    }
    let n = result.len();
    start(block, Source::Ours(result), identity as usize);
    complete(0, block, hr, n);
    S_OK
}

/// Take one of the runtime's own results into `out` (its Result function).
pub(crate) unsafe fn take(block: *mut Block, identity: *const u8, out: &mut [u8]) -> i32 {
    let mut used = 0;
    get_result(0, block, identity as *const c_void, out.len(), out.as_mut_ptr() as *mut c_void, &mut used)
}

struct Deliver {
    block: *mut Block,
    /// Cleanup to call after the completion routine (no result, or a failure).
    cleanup: Option<(Provider, usize)>,
}

unsafe extern "system" fn deliver(ctx: *mut c_void, _canceled: bool) {
    let d = Box::from_raw(ctx as *mut Deliver);
    if let Some(f) = (*d.block).callback {
        f(d.block);
    }
    if let Some((p, c)) = d.cleanup {
        call(p, CLEANUP, d.block, c, 0, std::ptr::null_mut());
    }
}

unsafe extern "system" fn do_work(ctx: *mut c_void, canceled: bool) {
    let block = ctx as *mut Block;
    if canceled {
        complete(0, block, E_ABORT, 0);
        return;
    }
    let src = with(|c| c.get(&(block as usize)).filter(|x| x.status == E_PENDING).map(|x| x.source.clone()));
    if let Some(Source::Provider(p, pc)) = src {
        let hr = call(p, DO_WORK, block, pc, 0, std::ptr::null_mut());
        if hr != E_PENDING {
            complete(0, block, hr, 0); // nothing if the provider completed it already
        }
    }
}

// Slot 3: XAsyncGetStatus(block, wait).
pub(crate) unsafe extern "system" fn get_status(_this: usize, block: *mut Block, wait: bool) -> i32 {
    let mut g = CALLS.lock().unwrap();
    loop {
        match g.get_or_insert_with(HashMap::new).get(&(block as usize)) {
            None => return E_INVALIDARG,
            Some(c) if c.status == E_PENDING && wait => g = DONE.wait(g).unwrap(),
            Some(c) => return c.status,
        }
    }
}

// Slot 4: XAsyncGetResultSize(block, out size).
pub(crate) unsafe extern "system" fn get_result_size(_this: usize, block: *mut Block, out: *mut usize) -> i32 {
    with(|c| match c.get(&(block as usize)) {
        None => E_INVALIDARG,
        Some(x) if x.status != S_OK => x.status,
        Some(x) => {
            if !out.is_null() {
                *out = x.size;
            }
            S_OK
        }
    })
}

// Slot 5: XAsyncCancel(block).
pub(crate) unsafe extern "system" fn cancel(_this: usize, block: *mut Block) {
    let src = with(|c| c.get(&(block as usize)).filter(|x| x.status == E_PENDING).map(|x| x.source.clone()));
    if let Some(Source::Provider(p, pc)) = src {
        call(p, CANCEL, block, pc, 0, std::ptr::null_mut());
    }
    complete(0, block, E_ABORT, 0);
}

unsafe extern "system" fn run_provider(op: u32, d: *const ProviderData) -> i32 {
    let d = &*d;
    match op {
        BEGIN => schedule(0, d.block, 0),
        DO_WORK => {
            let work: Work = std::mem::transmute(d.context);
            let hr = work(d.block);
            complete(0, d.block, hr, 0);
            hr
        }
        _ => S_OK,
    }
}

// Slot 6: XAsyncRun(block, work): the work on the block's queue's work port.
pub(crate) unsafe extern "system" fn run(_this: usize, block: *mut Block, work: Option<Work>) -> i32 {
    match work {
        Some(w) => begin(0, block, w as usize as *mut c_void, std::ptr::null(), std::ptr::null(), Some(run_provider)),
        None => E_INVALIDARG,
    }
}

// Slot 7: XAsyncBegin(block, context, identity, identity name, provider).
pub(crate) unsafe extern "system" fn begin(_this: usize, block: *mut Block, ctx: *mut c_void, identity: *const c_void, _name: *const i8, provider: Option<Provider>) -> i32 {
    let (Some(p), false) = (provider, block.is_null()) else { return E_INVALIDARG };
    start(block, Source::Provider(p, ctx as usize), identity as usize);
    let hr = call(p, BEGIN, block, ctx as usize, 0, std::ptr::null_mut());
    if hr < 0 {
        // A failed begin fails the call; no completion routine runs.
        with(|c| c.get_mut(&(block as usize)).filter(|x| x.status == E_PENDING).map(|x| x.status = hr));
        DONE.notify_all();
        return hr;
    }
    S_OK
}

// Slot 9: XAsyncSchedule(block, delay ms): the provider's do-work on the work port.
pub(crate) unsafe extern "system" fn schedule(_this: usize, block: *mut Block, delay_ms: u32) -> i32 {
    if block.is_null() {
        return E_INVALIDARG;
    }
    let due = (delay_ms > 0).then(|| Instant::now() + Duration::from_millis(delay_ms as u64));
    tasks::submit_to((*block).queue, WORK, Item { ctx: block as usize, cb: do_work, due })
}

// Slot 10: XAsyncComplete(block, result, result size).
pub(crate) unsafe extern "system" fn complete(_this: usize, block: *mut Block, hr: i32, size: usize) {
    if hr == E_PENDING {
        return;
    }
    let src = with(|c| {
        let x = c.get_mut(&(block as usize)).filter(|x| x.status == E_PENDING)?;
        x.status = hr;
        x.size = if hr < 0 { 0 } else { size };
        Some((x.source.clone(), x.size))
    });
    let Some((src, size)) = src else { return };
    DONE.notify_all();
    let cleanup = match src {
        Source::Provider(p, pc) if size == 0 => Some((p, pc)),
        _ => None,
    };
    if (*block).callback.is_none() {
        if let Some((p, pc)) = cleanup {
            call(p, CLEANUP, block, pc, 0, std::ptr::null_mut());
        }
        return;
    }
    let d = Box::into_raw(Box::new(Deliver { block, cleanup })) as usize;
    if tasks::submit_to((*block).queue, COMPLETION, Item { ctx: d, cb: deliver, due: None }) != S_OK {
        deliver(d as *mut c_void, true); // the queue is gone: the routine runs here
    }
}

// Slot 11: XAsyncGetResult(block, identity, buffer size, buffer, out used).
pub(crate) unsafe extern "system" fn get_result(_this: usize, block: *mut Block, identity: *const c_void, size: usize, buf: *mut c_void, used: *mut usize) -> i32 {
    let got = with(|c| match c.get(&(block as usize)) {
        None => Err(E_INVALIDARG),
        Some(x) if x.status != S_OK => Err(x.status),
        Some(x) if !identity.is_null() && identity as usize != x.identity => Err(E_INVALIDARG),
        Some(x) if x.size > size => Err(E_NOT_SUFFICIENT_BUFFER),
        Some(x) => Ok((x.source.clone(), x.size)),
    });
    let (src, n) = match got {
        Ok(v) => v,
        Err(e) => return e,
    };
    if !used.is_null() {
        *used = n;
    }
    match src {
        Source::Ours(bytes) => {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf as *mut u8, n);
            S_OK
        }
        Source::Provider(p, pc) => {
            let hr = call(p, GET_RESULT, block, pc, size, buf);
            call(p, CLEANUP, block, pc, 0, std::ptr::null_mut());
            hr
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicI32, Ordering};

    static SEEN: AtomicI32 = AtomicI32::new(0);
    unsafe extern "system" fn done(b: *mut Block) {
        SEEN.store(get_status(0, b, false), Ordering::SeqCst);
    }
    static ID: u8 = 0;
    static FLAG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    unsafe extern "system" fn flag(_: *mut Block) {
        FLAG.store(true, Ordering::SeqCst);
    }

    unsafe extern "system" fn provider(op: u32, d: *const ProviderData) -> i32 {
        let d = &*d;
        match op {
            BEGIN => schedule(0, d.block, 0),
            DO_WORK => {
                complete(0, d.block, S_OK, 4);
                S_OK
            }
            GET_RESULT => {
                *(d.buffer as *mut u32) = d.context as u32;
                S_OK
            }
            _ => S_OK,
        }
    }

    fn block(queue: usize) -> Block {
        Block { queue, context: std::ptr::null_mut(), callback: Some(done), internal: [0; 4] }
    }

    #[test]
    fn a_provider_call_runs_on_its_queue_and_gives_its_result() {
        unsafe {
            let mut q = 0;
            assert_eq!(tasks::create(0, 0, 3, &mut q), S_OK); // manual work, immediate completion
            let mut b = block(q);
            assert_eq!(begin(0, &mut b, 77 as *mut c_void, &ID as *const u8 as *const c_void, std::ptr::null(), Some(provider)), S_OK);
            assert_eq!(get_status(0, &mut b, false), E_PENDING);
            assert!(tasks::dispatch(0, q, 0, 0), "do-work is on the work port");
            assert_eq!(SEEN.load(Ordering::SeqCst), S_OK, "the completion routine ran, seeing it done");
            let mut n = 0;
            assert_eq!(get_result_size(0, &mut b, &mut n), S_OK);
            assert_eq!(n, 4);
            let (mut out, mut used) = (0u32, 0);
            assert_eq!(get_result(0, &mut b, std::ptr::null(), 4, &mut out as *mut u32 as *mut c_void, &mut used), S_OK);
            assert_eq!((out, used), (77, 4));
        }
    }

    #[test]
    fn our_own_calls_finish_at_once() {
        unsafe {
            // The process queue runs the routine on the thread pool: the block must outlive it.
            let b = Box::leak(Box::new(Block { callback: Some(flag), ..block(0) }));
            assert_eq!(finish(b, &ID, S_OK, 0x1234u64.to_le_bytes().to_vec()), S_OK);
            assert_eq!(get_status(0, b, true), S_OK);
            let mut out = [0u8; 8];
            assert_eq!(take(b, &ID, &mut out), S_OK);
            assert_eq!(u64::from_le_bytes(out), 0x1234);
            let other = 1u8;
            assert_eq!(take(b, &other, &mut out), E_INVALIDARG, "another call's Result is refused");
            let end = Instant::now() + Duration::from_secs(5);
            while !FLAG.load(Ordering::SeqCst) && Instant::now() < end {
                std::thread::yield_now();
            }
            assert!(FLAG.load(Ordering::SeqCst), "the completion routine ran on the process queue");
        }
    }
}
