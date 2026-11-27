//! The GDK task queue (XTaskQueue), written new from its public documentation: a queue has a
//! work port and a completion port, each with a dispatch mode (manual: the game calls
//! Dispatch; thread pool; serialized thread pool; immediate). Callbacks are
//! `fn(context, canceled)`. The game reaches it through the runtime interface
//! 073b7dcb-1fcf-4030-94be-e3c9eb623428 (exe: slots read from the forwarders, A-05 inferred).

use super::c_void;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

type Callback = unsafe extern "system" fn(*mut c_void, bool);
type Terminated = unsafe extern "system" fn(*mut c_void);

#[derive(Clone, Copy)]
struct Item {
    ctx: usize,
    cb: Callback,
    due: Option<Instant>,
}

struct Port {
    mode: u32,
    items: Mutex<VecDeque<Item>>,
    ready: Condvar,
    /// A serialized port's one worker is running.
    worker: AtomicBool,
}

pub(crate) struct Queue {
    refs: AtomicU32,
    ports: [Port; 2],
    terminated: AtomicBool,
}

#[cfg_attr(not(test), allow(dead_code))]
const MANUAL: u32 = 0;
const THREAD_POOL: u32 = 1;
const SERIALIZED: u32 = 2;
const IMMEDIATE: u32 = 3;

static QUEUES: host::Counter = host::Counter::new("sys: task queues made");
static CALLBACKS: host::Counter = host::Counter::new("sys: task queue callbacks run");

fn queue<'a>(h: usize) -> Option<&'a Queue> {
    unsafe { (h as *const Queue).as_ref() }
}

fn port(q: &Queue, p: u32) -> Option<&Port> {
    q.ports.get(p as usize)
}

unsafe fn run(it: Item, canceled: bool) {
    CALLBACKS.hit();
    (it.cb)(it.ctx as *mut c_void, canceled);
}

/// Hand a callback to its port as the port's mode says.
fn submit(q: &'static Queue, p: u32, it: Item) -> i32 {
    let Some(pt) = port(q, p) else { return E_INVALIDARG };
    if q.terminated.load(Ordering::Acquire) {
        return E_ABORT;
    }
    match pt.mode {
        IMMEDIATE if it.due.is_none() => unsafe { run(it, false) },
        THREAD_POOL => {
            // ponytail: a thread per callback; a pool if the counts show many.
            std::thread::spawn(move || {
                if let Some(d) = it.due {
                    std::thread::sleep(d.saturating_duration_since(Instant::now()));
                }
                unsafe { run(it, q.terminated.load(Ordering::Acquire)) }
            });
        }
        _ => {
            pt.items.lock().unwrap().push_back(it);
            pt.ready.notify_all();
            if pt.mode == SERIALIZED && !pt.worker.swap(true, Ordering::AcqRel) {
                std::thread::spawn(move || while !q.terminated.load(Ordering::Acquire) {
                    dispatch_one(q, p, u32::MAX);
                });
            }
        }
    }
    S_OK
}

/// Run one due callback from a port, waiting up to `timeout_ms` for one. True if one ran.
fn dispatch_one(q: &Queue, p: u32, timeout_ms: u32) -> bool {
    let Some(pt) = port(q, p) else { return false };
    let end = (timeout_ms != u32::MAX).then(|| Instant::now() + Duration::from_millis(timeout_ms as u64));
    let mut items = pt.items.lock().unwrap();
    loop {
        let now = Instant::now();
        if let Some(i) = items.iter().position(|it| it.due.map_or(true, |d| d <= now)) {
            let it = items.remove(i).unwrap();
            drop(items);
            unsafe { run(it, false) };
            return true;
        }
        if q.terminated.load(Ordering::Acquire) {
            return false;
        }
        let next_due = items.iter().filter_map(|it| it.due).min();
        let until = [end, next_due].into_iter().flatten().min();
        match until {
            Some(t) if t <= now => return false,
            Some(t) => items = pt.ready.wait_timeout(items, t - now).unwrap().0,
            None => items = pt.ready.wait(items).unwrap(),
        }
        if end.is_some_and(|e| Instant::now() >= e) && !items.iter().any(|it| it.due.map_or(true, |d| d <= Instant::now())) {
            return false;
        }
    }
}

const S_OK: i32 = 0;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const E_ABORT: i32 = 0x8000_4004u32 as i32;

// Slot 12: XTaskQueueCreate(work mode, completion mode, out handle).
pub(crate) unsafe extern "system" fn create(_this: usize, work: u32, completion: u32, out: *mut usize) -> i32 {
    if out.is_null() || work > IMMEDIATE || completion > IMMEDIATE {
        return E_INVALIDARG;
    }
    let mk = |mode| Port { mode, items: Mutex::new(VecDeque::new()), ready: Condvar::new(), worker: AtomicBool::new(false) };
    let q = Box::leak(Box::new(Queue { refs: AtomicU32::new(1), ports: [mk(work), mk(completion)], terminated: AtomicBool::new(false) }));
    if QUEUES.hit() <= 8 {
        host::log!("sys: task queue {:#x}: work mode {work}, completion mode {completion}", q as *const Queue as usize);
    }
    *out = q as *const Queue as usize;
    S_OK
}

// Slot 16: XTaskQueueDispatch(queue, port, timeout ms) -> bool.
pub(crate) unsafe extern "system" fn dispatch(_this: usize, q: usize, p: u32, timeout_ms: u32) -> bool {
    queue(q).is_some_and(|q| dispatch_one(q, p, timeout_ms))
}

// Slot 17: XTaskQueueCloseHandle(queue).
pub(crate) unsafe extern "system" fn close(_this: usize, q: usize) {
    if let Some(q) = queue(q) {
        // ponytail: queues are never freed (a callback may still hold one); counted only.
        q.refs.fetch_sub(1, Ordering::AcqRel);
    }
}

// Slot 22: XTaskQueueTerminate(queue, wait, context, terminated callback).
pub(crate) unsafe extern "system" fn terminate(_this: usize, q: usize, wait: bool, ctx: *mut c_void, cb: Option<Terminated>) -> i32 {
    let Some(q) = queue(q) else { return E_INVALIDARG };
    q.terminated.store(true, Ordering::Release);
    // Pending callbacks are told they were canceled, then the terminated callback runs.
    for pt in &q.ports {
        let pending: Vec<Item> = pt.items.lock().unwrap().drain(..).collect();
        pt.ready.notify_all();
        for it in pending {
            run(it, true);
        }
    }
    let ctx = ctx as usize;
    let done = move || {
        if let Some(cb) = cb {
            cb(ctx as *mut c_void)
        }
    };
    if wait {
        done();
    } else {
        std::thread::spawn(done);
    }
    S_OK
}

// Slot 29: called with no arguments before every queue call (a once-per-process start of
// the queue machinery, inferred). Nothing to do here.
pub(crate) unsafe extern "system" fn ensure(_this: usize) -> i32 {
    S_OK
}

/// The submit entry points are wired when the run shows their slots.
#[allow(dead_code)]
pub(crate) unsafe extern "system" fn submit_callback(_this: usize, q: usize, p: u32, ctx: *mut c_void, cb: Callback) -> i32 {
    match queue(q) {
        Some(q) => submit(&*(q as *const Queue), p, Item { ctx: ctx as usize, cb, due: None }),
        None => E_INVALIDARG,
    }
}
#[allow(dead_code)]
pub(crate) unsafe extern "system" fn submit_delayed(_this: usize, q: usize, p: u32, ms: u32, ctx: *mut c_void, cb: Callback) -> i32 {
    match queue(q) {
        Some(q) => submit(&*(q as *const Queue), p, Item { ctx: ctx as usize, cb, due: Some(Instant::now() + Duration::from_millis(ms as u64)) }),
        None => E_INVALIDARG,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static RAN: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "system" fn cb(ctx: *mut c_void, canceled: bool) {
        RAN.fetch_add(if canceled { 100 } else { ctx as usize }, Ordering::SeqCst);
    }

    #[test]
    fn a_manual_queue_runs_callbacks_when_dispatched_and_cancels_the_rest() {
        let mut q = 0;
        unsafe {
            assert_eq!(create(0, MANUAL, IMMEDIATE, &mut q), S_OK);
            assert!(!dispatch(0, q, 0, 0), "nothing yet");
            submit_callback(0, q, 0, 1 as *mut c_void, cb);
            submit_callback(0, q, 0, 2 as *mut c_void, cb);
            assert!(dispatch(0, q, 0, 0));
            assert_eq!(RAN.load(Ordering::SeqCst), 1);
            submit_callback(0, q, 1, 5 as *mut c_void, cb); // immediate port: runs now
            assert_eq!(RAN.load(Ordering::SeqCst), 6);
            submit_delayed(0, q, 0, 20, 7 as *mut c_void, cb);
            assert!(dispatch(0, q, 0, 0), "the undelayed one");
            assert!(dispatch(0, q, 0, 1000), "the delayed one, after its delay");
            assert_eq!(RAN.load(Ordering::SeqCst), 15);
            submit_callback(0, q, 0, 9 as *mut c_void, cb);
            assert_eq!(terminate(0, q, true, std::ptr::null_mut(), None), S_OK);
            assert_eq!(RAN.load(Ordering::SeqCst), 115, "the pending one canceled");
            assert!(!dispatch(0, q, 0, 0));
            close(0, q);
        }
    }
}
