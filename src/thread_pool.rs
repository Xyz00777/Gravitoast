//! Persistent zero-dependency worker thread pool for parallel physics and inference.

use std::cell::Cell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

thread_local! {
    static IN_POOL_EXECUTION: Cell<bool> = const { Cell::new(false) };
}

struct WorkerGuard(bool);

impl WorkerGuard {
    fn enter() -> Self {
        let prev = IN_POOL_EXECUTION.with(|c| {
            let old = c.get();
            c.set(true);
            old
        });
        Self(prev)
    }
}

impl Drop for WorkerGuard {
    fn drop(&mut self) {
        IN_POOL_EXECUTION.with(|c| c.set(self.0));
    }
}

struct JobInner {
    id: u64,
    num_chunks: usize,
    next_chunk: AtomicUsize,
    run_chunk: Arc<dyn Fn(usize) + Send + Sync>,
}

struct PoolState {
    shutdown: bool,
    next_job_id: u64,
    job: Option<Arc<JobInner>>,
    workers_finished_job: usize,
}

pub struct ThreadPool {
    num_threads: usize,
    spawned_workers: usize,
    submit_lock: Mutex<()>,
    state: Arc<(Mutex<PoolState>, Condvar, Condvar)>,
    handles: Vec<JoinHandle<()>>,
}

static CONFIGURED_THREADS: OnceLock<usize> = OnceLock::new();
static GLOBAL_POOL: OnceLock<ThreadPool> = OnceLock::new();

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
        .map(|n| n.get().clamp(2, 8))
        .unwrap_or(4)
}

/// Access the process-wide persistent worker pool.
pub fn global_pool() -> &'static ThreadPool {
    GLOBAL_POOL.get_or_init(|| ThreadPool::new(default_thread_count()))
}

impl ThreadPool {
    pub fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.max(1);
        let spawned_workers = num_threads.saturating_sub(1);
        let state = Arc::new((
            Mutex::new(PoolState {
                shutdown: false,
                next_job_id: 0,
                job: None,
                workers_finished_job: 0,
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        let mut handles = Vec::with_capacity(spawned_workers);
        for idx in 0..spawned_workers {
            let shared = Arc::clone(&state);
            let builder = thread::Builder::new().name(format!("nw-worker-{idx}"));
            let handle = builder
                .spawn(move || Self::worker_loop(shared, spawned_workers))
                .expect("failed to spawn worker thread");
            handles.push(handle);
        }
        Self {
            num_threads,
            spawned_workers,
            submit_lock: Mutex::new(()),
            state,
            handles,
        }
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    fn worker_loop(shared: Arc<(Mutex<PoolState>, Condvar, Condvar)>, spawned_workers: usize) {
        let _guard = WorkerGuard::enter();
        let (lock, work_cv, done_cv) = &*shared;
        let mut last_job_id = 0u64;
        loop {
            let job = {
                let mut guard = lock.lock().unwrap();
                while !guard.shutdown && guard.job.as_ref().is_none_or(|j| j.id == last_job_id) {
                    guard = work_cv.wait(guard).unwrap();
                }
                if guard.shutdown {
                    return;
                }
                let job = Arc::clone(guard.job.as_ref().unwrap());
                last_job_id = job.id;
                job
            };

            let _ = catch_unwind(AssertUnwindSafe(|| loop {
                let chunk_idx = job.next_chunk.fetch_add(1, Ordering::Relaxed);
                if chunk_idx >= job.num_chunks {
                    break;
                }
                (job.run_chunk)(chunk_idx);
            }));

            let mut guard = lock.lock().unwrap();
            guard.workers_finished_job += 1;
            if guard.workers_finished_job >= spawned_workers {
                done_cv.notify_all();
            }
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
        if self.spawned_workers == 0 || total <= chunk_size || in_worker {
            let mut out = Vec::with_capacity(total);
            for i in 0..total {
                out.push(f(&ctx, i));
            }
            return out;
        }

        let num_chunks = total.div_ceil(chunk_size);
        let slots: Arc<Vec<Mutex<Option<Vec<R>>>>> = Arc::new(
            (0..num_chunks).map(|_| Mutex::new(None)).collect(),
        );
        let slots_ref = Arc::clone(&slots);
        let f = Arc::new(f);
        let run_chunk: Arc<dyn Fn(usize) + Send + Sync> = Arc::new(move |chunk_idx| {
            let start = chunk_idx * chunk_size;
            let end = (start + chunk_size).min(total);
            let mut local = Vec::with_capacity(end - start);
            for idx in start..end {
                local.push(f(&ctx, idx));
            }
            *slots_ref[chunk_idx].lock().unwrap() = Some(local);
        });

        {
            let _submit = self.submit_lock.lock().unwrap();
            let (lock, work_cv, done_cv) = &*self.state;
            let job = {
                let mut guard = lock.lock().unwrap();
                guard.next_job_id += 1;
                guard.workers_finished_job = 0;
                let job = Arc::new(JobInner {
                    id: guard.next_job_id,
                    num_chunks,
                    next_chunk: AtomicUsize::new(0),
                    run_chunk,
                });
                guard.job = Some(Arc::clone(&job));
                work_cv.notify_all();
                job
            };

            let caller_res = {
                let _guard = WorkerGuard::enter();
                catch_unwind(AssertUnwindSafe(|| loop {
                    let chunk_idx = job.next_chunk.fetch_add(1, Ordering::Relaxed);
                    if chunk_idx >= job.num_chunks {
                        break;
                    }
                    (job.run_chunk)(chunk_idx);
                }))
            };

            {
                let mut guard = lock.lock().unwrap();
                while guard.workers_finished_job < self.spawned_workers {
                    guard = done_cv.wait(guard).unwrap();
                }
                guard.job = None;
            }

            if let Err(payload) = caller_res {
                std::panic::resume_unwind(payload);
            }
        }

        let mut out = Vec::with_capacity(total);
        for slot in slots.iter() {
            let chunk_vec = slot
                .lock()
                .unwrap()
                .take()
                .expect("worker chunk missing result");
            out.extend(chunk_vec);
        }
        out
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        let (lock, work_cv, _) = &*self.state;
        {
            let mut guard = lock.lock().unwrap();
            guard.shutdown = true;
            work_cv.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}
