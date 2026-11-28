//! Pipelines made on workers: the game's pipeline calls are answered at once with their object
//! (as the console's are, from its cached descriptions), and the host pipeline is made behind
//! them, from the library when it holds it. A draw or dispatch whose pipeline is still being
//! made waits for it, and makes it itself when no worker has started it. `VICTORY_PIPELINES_SYNC=1`: made inside the game's call, as before (for proofs).
//!
//! As the console makes them (the reference: 58 graphics, 122 compute and 83 mesh pipelines by
//! the first world frame, each at its first bind): a description is recorded (`park`) and made
//! only when a list first binds it (`urge`, to the front); only what an earlier run bound is made
//! ahead (`push`). A recorded one the game releases unbound is never made (`forget`).

use std::collections::{HashMap, VecDeque};
use std::sync::{Condvar, Mutex, OnceLock};

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PIPELINES_SYNC").as_deref() != Ok("1"))
}

type Work = Box<dyn FnOnce() + Send>;

#[derive(Default)]
struct Queue {
    jobs: HashMap<usize, Work>,
    order: VecDeque<usize>,
    urgent: VecDeque<usize>,
}

static Q: Mutex<Option<Queue>> = Mutex::new(None);
static READY: Condvar = Condvar::new();

static QUEUED: host::Counter = host::Counter::new("gfx: pipelines made on workers (the game's call answered at once)");
static URGED: host::Counter = host::Counter::new("gfx: pipelines a bind or draw moved to the front of the workers' queue");
static PARKED: host::Counter = host::Counter::new("gfx: pipeline descriptions recorded (made at their first bind)");
pub(crate) static FORGOTTEN: host::Counter = host::Counter::new("gfx: pipeline descriptions the game released before any bind (never made)");

fn start() {
    static START: std::sync::Once = std::sync::Once::new();
    START.call_once(|| {
        // Half the processor: the game's own threads keep the rest (the driver compiles on its own
        // threads besides).
        let n = (std::thread::available_parallelism().map_or(2, |n| n.get()) / 2).max(1);
        for _ in 0..n {
            std::thread::spawn(worker);
        }
        host::log!("gfx: {n} pipeline workers");
    });
}

/// Make `work` on a worker; `id` names it for `urge` (the game's pipeline object).
pub(crate) fn push(id: usize, work: Work) {
    start();
    QUEUED.hit();
    let mut g = Q.lock().unwrap();
    let q = g.get_or_insert_with(Default::default);
    q.jobs.insert(id, work);
    q.order.push_back(id);
    drop(g);
    READY.notify_one();
}

/// Record `work` for `id`: made only once `urge`d (its first bind).
pub(crate) fn park(id: usize, work: Work) {
    start();
    PARKED.hit();
    Q.lock().unwrap().get_or_insert_with(Default::default).jobs.insert(id, work);
}

/// A bind or a draw needs `id`: made next (true: it was waiting to be made).
pub(crate) fn urge(id: usize) -> bool {
    let mut g = Q.lock().unwrap();
    let Some(q) = g.as_mut() else { return false };
    if !q.jobs.contains_key(&id) {
        return false;
    }
    if !q.urgent.contains(&id) {
        URGED.hit();
        q.urgent.push_back(id);
        drop(g);
        READY.notify_one();
    }
    true
}

/// `id`'s work is still in the queue (no worker has started it).
pub(crate) fn queued(id: usize) -> bool {
    Q.lock().unwrap().as_ref().is_some_and(|q| q.jobs.contains_key(&id))
}

/// `id`'s work taken back unmade (the game released it), if no worker has started it.
pub(crate) fn forget(id: usize) -> Option<Work> {
    let w = Q.lock().unwrap().as_mut()?.jobs.remove(&id);
    if w.is_some() {
        FORGOTTEN.hit();
    }
    w
}

/// A draw needs `id` now: its work, if no worker has started it (made on the caller's thread,
/// `run_here`).
pub(crate) fn take(id: usize) -> Option<Work> {
    Q.lock().unwrap().as_mut()?.jobs.remove(&id)
}

/// Make taken work on this thread as a worker would (it may translate a program).
pub(crate) fn run_here(work: Work) {
    let was = WORKER.replace(true);
    work();
    WORKER.set(was);
}

thread_local! {
    static WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// This thread is a pipeline worker (the game's threads never translate a program).
pub(crate) fn on_worker() -> bool {
    WORKER.get()
}

fn worker() {
    WORKER.set(true);
    loop {
        let work = {
            let mut g = Q.lock().unwrap();
            loop {
                let q = g.get_or_insert_with(Default::default);
                let next = std::iter::from_fn(|| q.urgent.pop_front().or_else(|| q.order.pop_front())).find_map(|id| q.jobs.remove(&id));
                match next {
                    Some(w) => break w,
                    None => g = READY.wait(g).unwrap(),
                }
            }
        };
        work();
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn urged_work_goes_first_and_each_runs_once() {
        use std::sync::{Arc, Mutex};
        // No workers started: the queue's order is read directly.
        let mut q = super::Queue::default();
        let ran = Arc::new(Mutex::new(Vec::new()));
        for id in 1..=3usize {
            let r = ran.clone();
            q.jobs.insert(id, Box::new(move || r.lock().unwrap().push(id)));
            q.order.push_back(id);
        }
        q.urgent.push_back(3);
        while let Some(w) = std::iter::from_fn(|| q.urgent.pop_front().or_else(|| q.order.pop_front())).find_map(|id| q.jobs.remove(&id)) {
            w();
        }
        assert_eq!(*ran.lock().unwrap(), vec![3, 1, 2]);
    }

    #[test]
    fn a_parked_job_runs_only_once_urged_and_a_forgotten_one_never() {
        use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
        use std::sync::Arc;
        // Ids no other test uses (the queue is the process's).
        let (made, ran) = (Arc::new(AtomicU32::new(0)), Arc::new(AtomicU32::new(0)));
        let r = ran.clone();
        super::park(0xdead_0001, Box::new(move || {
            r.fetch_add(1, SeqCst);
        }));
        let m = made.clone();
        super::park(0xdead_0002, Box::new(move || {
            m.fetch_add(1, SeqCst);
        }));
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(ran.load(SeqCst), 0, "a parked job waits for its bind");
        assert!(super::urge(0xdead_0001));
        let t = std::time::Instant::now();
        while ran.load(SeqCst) == 0 && t.elapsed().as_secs() < 5 {
            std::thread::yield_now();
        }
        assert_eq!(ran.load(SeqCst), 1, "urged: made on a worker");
        assert!(!super::urge(0xdead_0001), "made: nothing left to urge");
        assert!(super::forget(0xdead_0002).is_some());
        assert!(!super::urge(0xdead_0002));
        assert_eq!(made.load(SeqCst), 0, "forgotten: never made");
    }

    #[test]
    fn a_description_bound_before_is_made_ahead_and_another_waits_for_its_bind() {
        use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
        use std::sync::Arc;
        let _b = crate::pipelib::BOUND_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let (k_before, k_new) = (0x5eed_0001u128, 0x5eed_0002u128);
        crate::pipelib::bound_before_for_tests(k_before);
        let ahead = crate::AHEAD.get();
        let (a, b) = (crate::later_pipeline(), crate::later_pipeline());
        let (ran_a, ran_b) = (Arc::new(AtomicU32::new(0)), Arc::new(AtomicU32::new(0)));
        let r = ran_a.clone();
        crate::later_or_at_bind(a, k_before, Box::new(move || {
            r.fetch_add(1, SeqCst);
        }));
        let r = ran_b.clone();
        crate::later_or_at_bind(b, k_new, Box::new(move || {
            r.fetch_add(1, SeqCst);
        }));
        assert_eq!(crate::AHEAD.get(), ahead + 1);
        let t = std::time::Instant::now();
        while ran_a.load(SeqCst) == 0 && t.elapsed().as_secs() < 5 {
            std::thread::yield_now();
        }
        assert_eq!(ran_a.load(SeqCst), 1, "bound in an earlier run: made with no bind");
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(ran_b.load(SeqCst), 0, "new: waits for its first bind");
        assert!(super::forget(b as usize).is_some());
    }
}
