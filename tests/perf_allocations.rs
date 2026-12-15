use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingAllocator;

static ALLOCATION_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: this allocator forwards the unchanged layout to System.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: pointer and layout came from the matching System allocation.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: pointer and layout came from System and size is forwarded unchanged.
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn allocations_during<T>(action: impl FnOnce() -> T) -> (T, usize) {
    ALLOCATION_COUNT.store(0, Ordering::SeqCst);
    let result = action();
    let allocations = ALLOCATION_COUNT.load(Ordering::SeqCst);
    (result, allocations)
}

fn legacy_preserve_seed_angles(angles: &[f64]) -> Vec<f64> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for &angle in angles {
        if angle.is_finite() {
            let normalized = angle.rem_euclid(360.0);
            if seen.insert(newtonwars_bot::protocol::canon_f64_bits(normalized)) {
                out.push(normalized);
            }
        }
    }
    out.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    out
}

#[test]
fn candidate_angle_dedup_reduces_allocations_without_changing_results() {
    let input = [12.0, 372.0, f64::NAN, -4.0, 356.0, 0.0, -0.0];

    let (baseline, baseline_allocations) =
        allocations_during(|| legacy_preserve_seed_angles(&input));
    let (optimized, optimized_allocations) =
        allocations_during(|| newtonwars_bot::visible_refinement::preserve_seed_angles(&input));

    assert_eq!(
        optimized
            .iter()
            .map(|angle| angle.to_bits())
            .collect::<Vec<_>>(),
        baseline
            .iter()
            .map(|angle| angle.to_bits())
            .collect::<Vec<_>>()
    );
    assert!(
        optimized_allocations < baseline_allocations,
        "baseline={baseline_allocations}, optimized={optimized_allocations}"
    );

    let signed_zero_first = [-0.0, 0.0, 360.0, -360.0];
    let baseline = legacy_preserve_seed_angles(&signed_zero_first);
    let optimized = newtonwars_bot::visible_refinement::preserve_seed_angles(&signed_zero_first);
    assert_eq!(
        optimized
            .iter()
            .map(|angle| angle.to_bits())
            .collect::<Vec<_>>(),
        baseline
            .iter()
            .map(|angle| angle.to_bits())
            .collect::<Vec<_>>(),
        "dedup must preserve the first representative's sign"
    );
}
