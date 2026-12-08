//! Persistent zero-dependency worker thread pool for parallel physics and inference.

use std::cell::Cell;
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::thread::{self, JoinHandle};

thread_local! {
    static IN_POOL_EXECUTION: Cell<bool> = const { Cell::new(false) };
}

struct Job {
    chunks: std::ops::Range<usize>,
    run_chunk: Arc<dyn Fn(usize) + Send + Sync>,
}

struct PoolState {
    shutdown: bool,
    jobs: VecDeque<Job>,
}

pub struct ThreadPool {
    num_threads: usize,
    state: Arc<(Mutex<PoolState>, Condvar)>,
    handles: Vec<JoinHandle<()>>,
}

static CONFIGURED_THREADS: OnceLock<usize> = OnceLock::new();
static GLOBAL_POOL: OnceLock<ThreadPool> = OnceLock::new();

#[cfg(test)]
mod tests {
    use super::{automatic_thread_count, ThreadPool};
    use std::sync::{mpsc, Arc, Mutex};
    use std::thread;
    use std::time::Duration;

    #[test]
    fn another_batch_can_finish_while_a_slow_chunk_is_running() {
        let pool = Arc::new(ThreadPool::new(2));
        let (blocked_tx, blocked_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let first = Arc::clone(&pool);
        let slow_batch = thread::spawn(move || {
            first.par_map(2, 1, Arc::new((blocked_tx, Mutex::new(release_rx))), |ctx, i| {
                if i == 0 {
                    ctx.0.send(()).expect("test receives start signal");
                    ctx.1.lock().expect("test gate").recv().expect("test releases chunk");
                }
                i
            })
        });
        blocked_rx.recv().expect("slow chunk started");

        let (fast_tx, fast_rx) = mpsc::channel();
        let fast_batch = thread::spawn(move || {
            let result = pool.par_map(3, 1, Arc::new(()), |_, i| i * 2);
            fast_tx.send(result).expect("test receives results");
        });
        let overlapped = fast_rx.recv_timeout(Duration::from_secs(2));
        release_tx.send(()).expect("slow chunk still waiting");

        assert_eq!(slow_batch.join().expect("slow batch finishes"), [0, 1]);
        fast_batch.join().expect("fast batch finishes");
        assert_eq!(overlapped.expect("free worker runs the other batch"), [0, 2, 4]);
    }

    #[test]
    fn one_worker_handles_nested_batches_and_survives_a_panicking_chunk() {
        let pool = Arc::new(ThreadPool::new(1));
        let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.par_map(2, 1, Arc::new(()), |_, i| assert_ne!(i, 1, "test panic"))
        }));
        assert!(failure.is_err());

        let result = pool.par_map(1, 1, Arc::clone(&pool), |inner, _| {
            inner.par_map(3, 1, Arc::new(()), |_, i| i * 2)
        });
        assert_eq!(result, [vec![0, 2, 4]]);
    }

    #[test]
    fn automatic_threads_leave_headroom_without_capping_large_machines() {
        assert_eq!([1, 2, 4, 8, 16, 32].map(automatic_thread_count), [1, 1, 3, 6, 14, 30]);
    }
}

/// Configure the thread count for the global worker pool before first use.
pub fn set_global_thread_count(threads: usize) {
    let _ = CONFIGURED_THREADS.set(threads.max(1));
}

/// Return the default worker count based on `NW_THREADS` or hardware parallelism.
pub fn default_thread_count() -> usize {
    if let Some(&configured) = CONFIGURED_THREADS.get() {
        return configured;
    }
    if let Ok(val) = std::env::var("NW_THREADS") {
        if let Ok(parsed) = val.trim().parse::<usize>() {
            if parsed >= 1 {
                return parsed;
            }
        }
    }
    thread::available_parallelism()
        .map(|n| automatic_thread_count(n.get()))
        .unwrap_or(1)
}

const fn automatic_thread_count(available: usize) -> usize {
    let reserve = if available >= 8 { 2 } else { 1 };
    match available.saturating_sub(reserve) {
        0 => 1,
        threads => threads,
    }
}

/// Access the process-wide persistent worker pool.
pub fn global_pool() -> &'static ThreadPool {
    GLOBAL_POOL.get_or_init(|| ThreadPool::new(default_thread_count()))
}

impl ThreadPool {
    pub fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.max(1);
        let state = Arc::new((
            Mutex::new(PoolState {
                shutdown: false,
                jobs: VecDeque::new(),
            }),
            Condvar::new(),
        ));
        let mut handles = Vec::with_capacity(num_threads);
        for idx in 0..num_threads {
            let shared = Arc::clone(&state);
            let builder = thread::Builder::new().name(format!("nw-worker-{idx}"));
            let handle = builder
                .spawn(move || Self::worker_loop(shared))
                .expect("failed to spawn worker thread");
            handles.push(handle);
        }
        Self {
            num_threads,
            state,
            handles,
        }
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub(crate) fn balanced_chunk_size(&self, total: usize, max_chunk_size: usize) -> usize {
        (total / self.num_threads).clamp(1, max_chunk_size)
    }

    fn worker_loop(shared: Arc<(Mutex<PoolState>, Condvar)>) {
        IN_POOL_EXECUTION.with(|flag| flag.set(true));
        let (lock, work_cv) = &*shared;
        loop {
            let (run_chunk, index) = {
                let guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
                let mut guard = work_cv
                    .wait_while(guard, |state| !state.shutdown && state.jobs.is_empty())
                    .unwrap_or_else(PoisonError::into_inner);
                if guard.shutdown {
                    return;
                }
                let Some(mut job) = guard.jobs.pop_front() else {
                    continue;
                };
                let Some(index) = job.chunks.next() else {
                    continue;
                };
                let run_chunk = Arc::clone(&job.run_chunk);
                if !job.chunks.is_empty() {
                    guard.jobs.push_back(job);
                }
                (run_chunk, index)
            };
            run_chunk(index);
        }
    }

    /// Map `0..total` items across persistent worker threads in dynamic chunks of `chunk_size`.
    pub fn par_map<C, R, F>(
        &self,
        total: usize,
        chunk_size: usize,
        ctx: Arc<C>,
        f: F,
    ) -> Vec<R>
    where
        C: Send + Sync + 'static,
        R: Send + 'static,
        F: Fn(&C, usize) -> R + Send + Sync + 'static,
    {
        if total == 0 {
            return Vec::new();
        }
        let chunk_size = chunk_size.max(1);
        let in_worker = IN_POOL_EXECUTION.with(|c| c.get());
        if in_worker {
            let mut out = Vec::with_capacity(total);
            for i in 0..total {
                out.push(f(&ctx, i));
            }
            return out;
        }

        let num_chunks = total.div_ceil(chunk_size);
        let (result_tx, result_rx) = mpsc::channel();
        let run_chunk: Arc<dyn Fn(usize) + Send + Sync> = Arc::new(move |chunk_idx| {
            let start = chunk_idx * chunk_size;
            let end = start.saturating_add(chunk_size).min(total);
            let result = catch_unwind(AssertUnwindSafe(|| {
                (start..end).map(|idx| f(&ctx, idx)).collect::<Vec<_>>()
            }));
            let _ = result_tx.send((chunk_idx, result));
        });

        {
            let (lock, work_cv) = &*self.state;
            let mut guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
            guard.jobs.push_back(Job {
                chunks: 0..num_chunks,
                run_chunk,
            });
            if num_chunks == 1 {
                work_cv.notify_one();
            } else {
                work_cv.notify_all();
            }
        }

        let mut slots: Vec<_> = (0..num_chunks).map(|_| None).collect();
        for (index, result) in result_rx.into_iter().take(num_chunks) {
            slots[index] = Some(result);
        }
        let mut out = Vec::with_capacity(total);
        for slot in slots {
            match slot {
                Some(Ok(chunk)) => out.extend(chunk),
                Some(Err(payload)) => std::panic::resume_unwind(payload),
                None => std::panic::resume_unwind(Box::new("worker chunk missing result")),
            }
        }
        out
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        let (lock, work_cv) = &*self.state;
        {
            let mut guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
            guard.shutdown = true;
            work_cv.notify_all();
        }
        let current = thread::current().id();
        for handle in self.handles.drain(..) {
            if handle.thread().id() != current {
                let _ = handle.join();
            }
        }
    }
}
