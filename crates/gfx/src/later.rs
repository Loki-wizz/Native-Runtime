//! Pipelines made on workers: the game's pipeline calls are answered at once with their object
//! (as the console's are, from its cached descriptions), and the host pipeline is made behind
//! them, from the library when it holds it. A draw or dispatch whose pipeline is still being
//! made is skipped and counted (load time: 0 once warm); the pipeline it waits for goes to the
//! front. `VICTORY_PIPELINES_SYNC=1`: made inside the game's call, as before (for proofs).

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
static URGED: host::Counter = host::Counter::new("gfx: pipelines a draw waited for, moved to the front of the workers' queue");

/// Make `work` on a worker; `id` names it for `urge` (the game's pipeline object).
pub(crate) fn push(id: usize, work: Work) {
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
    QUEUED.hit();
    let mut g = Q.lock().unwrap();
    let q = g.get_or_insert_with(Default::default);
    q.jobs.insert(id, work);
    q.order.push_back(id);
    drop(g);
    READY.notify_one();
}

/// A draw waits for `id`: made next.
pub(crate) fn urge(id: usize) {
    let mut g = Q.lock().unwrap();
    let Some(q) = g.as_mut() else { return };
    if q.jobs.contains_key(&id) && !q.urgent.contains(&id) {
        URGED.hit();
        q.urgent.push_back(id);
    }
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
}
