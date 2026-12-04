# Hidden-planet discovery A/B benchmark

Run the same fixed synthetic 12-planet layout and 18 deterministically generated
flight traces in two fresh test processes. The benchmark reports matched counts,
false positives, misses, mean position/radius/mass errors, and elapsed time after
each 3-trace checkpoint and for the whole fit. Timings include fitting and
checkpoint evaluation; compare repeated runs on the same machine/build.

From the repository root, with Nix-provided Rust tools:

Subcell discovery is the default. Set `NW_GRAVITY_SUBCELL_DISCOVERY=0` to run the
legacy cell-only comparison; `=1` explicitly selects subcell discovery.

```sh
nix-shell -p cargo rustc gcc --run 'NW_GRAVITY_SUBCELL_DISCOVERY=0 cargo test --release --test hidden_planet_geometry multi_planet_discovery_and_debris_traces_recover_twelve_planets -- --exact --nocapture'
nix-shell -p cargo rustc gcc --run 'NW_GRAVITY_SUBCELL_DISCOVERY=1 cargo test --release --test hidden_planet_geometry multi_planet_discovery_and_debris_traces_recover_twelve_planets -- --exact --nocapture'
```

Repeat both commands as a pair to gauge timing variability. Keep the workload,
release profile, machine, and command order fixed. The synthetic geometry is
known ground truth; this benchmark makes no claim about any external map's
quality.
