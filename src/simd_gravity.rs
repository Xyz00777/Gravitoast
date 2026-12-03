pub fn gravity_accelerations(
    xs: &[f64],
    ys: &[f64],
    planets: &[(f64, f64, f64, f64)],
    ax: &mut [f64],
    ay: &mut [f64],
) {
    assert_eq!(xs.len(), ys.len());
    assert_eq!(xs.len(), ax.len());
    assert_eq!(xs.len(), ay.len());

    let finite_inputs = xs.iter().chain(ys).all(|value| value.is_finite())
        && planets.iter().all(|&(x, y, radius_sq, mass)| {
            x.is_finite() && y.is_finite() && radius_sq.is_finite() && mass.is_finite()
        });
    if finite_inputs && sse2_available() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            // SAFETY: the preceding assertions equalize slice lengths, and
            // runtime feature detection proves SSE2 is available.
            unsafe { x86::gravity_accelerations_sse2(xs, ys, planets, ax, ay) };
            return;
        }
    }

    scalar_gravity_accelerations(xs, ys, planets, ax, ay);
}

fn sse2_available() -> bool {
    #[cfg(miri)]
    {
        false
    }
    #[cfg(all(not(miri), target_arch = "x86"))]
    {
        std::arch::is_x86_feature_detected!("sse2")
    }
    #[cfg(all(not(miri), target_arch = "x86_64"))]
    {
        std::arch::is_x86_feature_detected!("sse2")
    }
    #[cfg(all(not(miri), not(any(target_arch = "x86", target_arch = "x86_64"))))]
    {
        false
    }
}

fn scalar_gravity_accelerations(
    xs: &[f64],
    ys: &[f64],
    planets: &[(f64, f64, f64, f64)],
    ax: &mut [f64],
    ay: &mut [f64],
) {
    for index in 0..xs.len() {
        (ax[index], ay[index]) = scalar_acceleration(xs[index], ys[index], planets);
    }
}

fn scalar_acceleration(qx: f64, qy: f64, planets: &[(f64, f64, f64, f64)]) -> (f64, f64) {
    let mut pax = 0.0;
    let mut pay = 0.0;
    for &(pcx, pcy, radius_sq, mass) in planets {
        let dx = pcx - qx;
        let dy = pcy - qy;
        let d2 = (dx * dx + dy * dy).max(radius_sq).max(1e-6);
        let inv_d = 1.0 / d2.sqrt();
        let force = mass * inv_d * inv_d * inv_d;
        pax += dx * force;
        pay += dy * force;
    }
    (pax, pay)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn gravity_accelerations_sse2(
        xs: &[f64],
        ys: &[f64],
        planets: &[(f64, f64, f64, f64)],
        ax: &mut [f64],
        ay: &mut [f64],
    ) {
        let mut index = 0;
        while index + 1 < xs.len() {
            let qx = _mm_set_pd(xs[index + 1], xs[index]);
            let qy = _mm_set_pd(ys[index + 1], ys[index]);
            let mut pax = _mm_setzero_pd();
            let mut pay = _mm_setzero_pd();

            for &(pcx, pcy, radius_sq, mass) in planets {
                let dx = _mm_sub_pd(_mm_set1_pd(pcx), qx);
                let dy = _mm_sub_pd(_mm_set1_pd(pcy), qy);
                let d2 = _mm_add_pd(_mm_mul_pd(dx, dx), _mm_mul_pd(dy, dy));
                let d2 = _mm_max_pd(d2, _mm_set1_pd(radius_sq));
                let d2 = _mm_max_pd(d2, _mm_set1_pd(1e-6));
                let inv_d = _mm_div_pd(_mm_set1_pd(1.0), _mm_sqrt_pd(d2));
                let force = _mm_mul_pd(
                    _mm_mul_pd(_mm_mul_pd(_mm_set1_pd(mass), inv_d), inv_d),
                    inv_d,
                );
                pax = _mm_add_pd(pax, _mm_mul_pd(dx, force));
                pay = _mm_add_pd(pay, _mm_mul_pd(dy, force));
            }

            let mut result_x = [0.0; 2];
            let mut result_y = [0.0; 2];
            _mm_storeu_pd(result_x.as_mut_ptr(), pax);
            _mm_storeu_pd(result_y.as_mut_ptr(), pay);
            ax[index] = result_x[0];
            ax[index + 1] = result_x[1];
            ay[index] = result_y[0];
            ay[index + 1] = result_y[1];
            index += 2;
        }

        if index < xs.len() {
            let (last_x, last_y) = super::scalar_acceleration(xs[index], ys[index], planets);
            ax[index] = last_x;
            ay[index] = last_y;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{gravity_accelerations, scalar_acceleration};
    use std::time::Instant;

    const PLANETS: [(f64, f64, f64, f64); 3] = [
        (200.0, -30.0, 900.0, 1800.0),
        (-80.0, 150.0, 625.0, 1250.0),
        (0.0, 0.0, 400.0, 800.0),
    ];

    #[test]
    fn gravity_accelerations_match_scalar_per_grid_point() {
        // Given grid positions and planet parameters, including points whose
        // squared distance is clamped by the planet radius.
        let xs = [-450.0, -10.0, 0.0, 120.0, 499.0];
        let ys = [-490.0, 20.0, 0.0, 230.0, 510.0];
        let mut ax = [0.0; 5];
        let mut ay = [0.0; 5];

        // When evaluating the batch through runtime dispatch.
        gravity_accelerations(&xs, &ys, &PLANETS, &mut ax, &mut ay);

        // Then each lane must be bit-identical to the original scalar order.
        for index in 0..xs.len() {
            let expected = scalar_acceleration(xs[index], ys[index], &PLANETS);
            assert_eq!(ax[index].to_bits(), expected.0.to_bits());
            assert_eq!(ay[index].to_bits(), expected.1.to_bits());
        }
    }

    #[test]
    #[cfg(all(not(miri), any(target_arch = "x86", target_arch = "x86_64")))]
    fn sse2_accelerations_match_scalar_across_a_hidden_grid_row() {
        if !super::sse2_available() {
            return;
        }
        let xs: [f64; 145] = std::array::from_fn(|index| -490.0 + index as f64 * 20.0);
        let ys = [37.0; 145];
        let planets: Vec<(f64, f64, f64, f64)> = (0..24)
            .map(|index| {
                let index = index as f64;
                (
                    index * 71.0 - 430.0,
                    index * 39.0 - 300.0,
                    400.0,
                    800.0 + index,
                )
            })
            .collect();
        let mut actual_x = [0.0; 145];
        let mut actual_y = [0.0; 145];

        // SAFETY: the test skips CPUs without SSE2 and uses same-length arrays.
        unsafe {
            super::x86::gravity_accelerations_sse2(
                &xs,
                &ys,
                &planets,
                &mut actual_x,
                &mut actual_y,
            );
        }

        for index in 0..xs.len() {
            let expected = scalar_acceleration(xs[index], ys[index], &planets);
            assert_eq!(actual_x[index].to_bits(), expected.0.to_bits());
            assert_eq!(actual_y[index].to_bits(), expected.1.to_bits());
        }
    }

    #[test]
    #[ignore = "run with --release --ignored --nocapture for kernel timing"]
    #[cfg(all(not(miri), any(target_arch = "x86", target_arch = "x86_64")))]
    fn benchmark_scalar_vs_sse2_hidden_grid_row() {
        if !super::sse2_available() {
            eprintln!("SSE2 unavailable; benchmark skipped");
            return;
        }
        let xs: [f64; 145] = std::array::from_fn(|index| -490.0 + index as f64 * 20.0);
        let ys = [37.0; 145];
        let planets: Vec<(f64, f64, f64, f64)> = (0..24)
            .map(|index| {
                let index = index as f64;
                (
                    index * 71.0 - 430.0,
                    index * 39.0 - 300.0,
                    400.0,
                    800.0 + index,
                )
            })
            .collect();
        let mut scalar_x = [0.0; 145];
        let mut scalar_y = [0.0; 145];
        let mut vector_x = [0.0; 145];
        let mut vector_y = [0.0; 145];
        let iterations = 2_000;

        let start = Instant::now();
        for _ in 0..iterations {
            super::scalar_gravity_accelerations(&xs, &ys, &planets, &mut scalar_x, &mut scalar_y);
            std::hint::black_box((&scalar_x, &scalar_y));
        }
        let scalar_time = start.elapsed();

        let start = Instant::now();
        for _ in 0..iterations {
            // SAFETY: runtime feature detection above proves SSE2 is available.
            unsafe {
                super::x86::gravity_accelerations_sse2(
                    &xs,
                    &ys,
                    &planets,
                    &mut vector_x,
                    &mut vector_y,
                );
            }
            std::hint::black_box((&vector_x, &vector_y));
        }
        let simd_time = start.elapsed();
        assert_eq!(scalar_x, vector_x);
        assert_eq!(scalar_y, vector_y);
        eprintln!(
            "2,000 x 145-point x 24-planet batches: scalar={scalar_time:?}, sse2={simd_time:?}, speedup={:.2}x",
            scalar_time.as_secs_f64() / simd_time.as_secs_f64()
        );
    }
}
