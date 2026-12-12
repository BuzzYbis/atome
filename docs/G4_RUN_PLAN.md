# G4 run plan: M8c at full scale on real `JEFF-3.3` data, in one session

Status: plan, 2026-12-12. Background:
- the M8c simulations: [REVIEW.md](REVIEW.md) §22;
- the GPU platforms: [ROADMAP.md](ROADMAP.md) Milestones 8b and 8c.

## 1. Goal

One session on a Colab G4 (RTX PRO 6000 Blackwell, 96 GB) that produces everything the Mac cannot run:

1. **The GPU tests and the CPU-oracle parity.**
2. **The M0–M8c suite at `extreme`**, comparable with the earlier G4 runs (333.7 s for M0–M8b).
3. **The M8c simulations at the scale of their targets:**
   - the 21-point 33G S-curve as one batch;
   - the 59-run coupled steady state;
   - the 59-run 100 s CRW and ULOF transients.
4. **The M8c steady-state BEPU on the `JEFF-3.3` covariance bundle.** This bundle carries the pin form factors and SPH factors computed with OpenMC from the same `JEFF-3.3` data.
5. **One archive with everything**, for the Typst reports and the next decision: performance passes on M0–M8, or M9 first.

The G4 is hard to get, so everything that does not need it is built **before**, on a cheaper runtime. The `JEFF-3.3` work runs on each runtime's local disk (`/content/atome_local`), never on Drive, whose FUSE mount is slow (REVIEW §22.11). The bundle built in Phase 1 travels in its archive and goes back to the G4 through `--jeff-bundle`. The G4 session only runs GPU work and packs.

## 2. Phase 0: preparation on the Mac (code), done 2026-12-12

| # | Work | State |
| :--- | :--- | :--- |
| 0.1 | `--install-openmc` in `scripts/colab_jeff33_pipeline.sh` | Done. It fetches micromamba (one static executable, no Python) and creates an OpenMC 0.15 environment from conda-forge (`openmc=0.15.*=*nompi*`, falling back to the default build). It downloads the official `JEFF-3.3` HDF5 library and points `OPENMC_CROSS_SECTIONS` at it. The environment, the 2.7 GB archive and the extracted library live on the runtime's local disk (`/content/atome_local`). The download resumes and checks the byte count. |
| 0.2 | CPU-only `scripts/colab cpu --mode jeff` | Done. No GPU needed. It takes the Service A executable from the build cache, or builds the OxCaml switch once and caches the executable. Then it builds the bundle with OpenMC (`--no-openmc` to skip it), runs a `fast` CPU M8c steady run on it and packs `export/atome_colab_jeff.tar.gz`. |
| 0.3 | `--mode gpu` reuses a bundle | Done. `--jeff-bundle <dir>` copies a schema `2.0.0` bundle to the local disk and uses it. Without it, a bundle already built in the same runtime is reused (`--rebuild-jeff` forces a rebuild); otherwise the bundle is built there. Only the M8c steady BEPU then runs on it. |
| 0.4 | Library size | 2,706,223,740 bytes (`jeff33.tar.xz`, from a one-byte ranged request). It extracts to several GB of runtime-local disk; nothing goes to Drive. |
| 0.5 | Dry runs of every mode (`jeff`, `gpu`, `full`, `m8b-only`), the cached-bundle reuse and `--rebuild-jeff`/`--no-openmc` | Done. The packing and its exit trap were tested on a mock repository. Nothing has run on Colab yet. |

**Sources:**
- OpenMC on conda-forge: `conda-forge::openmc`, 0.15.3 for `linux-64`.
- The official `JEFF-3.3` HDF5 library ([openmc.org/data](https://openmc.org/data), `.tar.xz`): https://anl.box.com/shared/static/4jwkvrr9pxlruuihcrgti75zde6g7bum.xz
  - neutron data at 250, 293.6, 600, 900, 1200 and 2500 K, from `NJOY` 2016.68 ACE files;
  - thermal scattering included;
  - photoatomic data from ENDF/B-VIII.0;
  - C13 and O17 from TENDL-2019.

## 3. Phase 1: the `JEFF-3.3` bundle on a High-RAM CPU runtime (no GPU)

```sh
./scripts/colab cpu --mode jeff        # High-RAM CPU runtime; result export/atome_colab_jeff.tar.gz
```

**Steps.** Everything is under `/content/atome_local`; a step already done in the same runtime is skipped:
1. Service A executable (OxCaml switch, the slowest step);
2. `JEFF33-n.tgz` (469 MB, md5-checked);
3. the `NJOY2016` build;
4. `GROUPR` + `ERRORR` per nuclide;
5. OpenMC and its `JEFF-3.3` library;
6. the five OpenMC Tier 1 runs;
7. the bundle `/content/atome_local/bundles/spx_jeff33_ecco33_v20`.

**Keep the bundle.** The archive `export/atome_colab_jeff.tar.gz` (copied to `/content` and to Drive) holds it in `export/colab_jeff/jeff33_bundle`. Keep it: Phases 2 and 3 upload it back with `--jeff-bundle`.

**Checks before going further:**
- `inspect-bundle`: schema `2.0.0`, 33 groups, the 10 Superphénix region ids, `uq_covariance_zais` listing U-235/238 and Pu-239/240/241 at least.
- `verify-2g-kinf` and a `fast` CPU run with the bundle:
  ```sh
  make m8c-bench BUNDLE=<bundle> M8C_STAGES=steady PRECISION=fast M8C_LANES=4
  ```
  It should return a plausible `k_hot` and spread, and no failed replicas.
- The OpenMC statepoints exist for all five decks, and the pin form factors are in the bundle (`has_pin_form_factors`).
- Per-nuclide covariance sanity: `clip_frobenius_rel` small (below about 0.05) and relative standard deviations of a few %. Anything odd goes back to Service A before the G4.

## 4. Phase 2: rehearsal on an L4 (recommended)

```sh
./scripts/colab l4 --precision standard --mode gpu --jeff-bundle /content/jeff33_bundle
```

`/content/jeff33_bundle` is the `export/colab_jeff/jeff33_bundle` folder from the Phase 1 archive, uploaded to the runtime. Without `--jeff-bundle`, the run builds the bundle itself.

This is the same path as the G4 at a lower cost: it finds script, memory or CUDA problems before the G4 session.

What to read in `export/colab_l4/SUMMARY.txt`:
- the GPU tests;
- the S-curve parity (`|dk| <= 1e-10`, or the value reached);
- the lanes the memory plan chose;
- failed replicas (`failed.csv`);
- the transient boiling counts;
- the run time of each stage.

## 5. Phase 3: the G4 session

```sh
./scripts/colab g4 --precision extreme --mode gpu --jeff-bundle /content/jeff33_bundle
```

**Expected content and time.** These are estimates from the earlier G4 runs and the M2 measurements of §22; the real figures are what this run is for.

| Step | Estimate | Reads |
| :--- | :--- | :--- |
| Build, GPU tests, oracle parity | ~10 min (cached `cargo` target: less) | `logs/gpu_tests.log`, `cuda_oracle/` |
| M8c pre-flight (`fast`) | ~1 min | `m8c_preflight/` |
| M0–M8b stages at `extreme` | ~6 min (333.7 s before) | `docs/results_gpu/g4/m0_m8_suite.csv` |
| M8c S-curve, 21 points, 220,560 cells × 33G | ~1 min: 21 × 0.97 s independent, then one or two batches. The memory plan allows about 17 lanes at about 4.3 GB each. | `m8c_bench/scurve/scurve_summary.csv` against the 5 s target |
| M8c steady BEPU, 59 replicas (standard mesh, two groups) | ~2–4 min | `m8c_bench/steady/summary.csv` against the 60 s target |
| M8c transients, 2 × 59 runs of 100 s on the host CPU | ~5–10 min, depending on the host cores | `m8c_bench/transient_*/` against the 5 min target |
| M8c steady BEPU on the `JEFF-3.3` bundle, 33 groups | ~5–10 min | `m8c_jeff33/` |

**Total:** about 30–45 minutes with `--jeff-bundle`. Without it, add the Service A build, `NJOY` and OpenMC on the G4.

**Optional, if the session allows:** the whole suite on the `JEFF-3.3` bundle:
```sh
./scripts/colab g4 --precision extreme --mode full --bundle <bundle>
```
This is the first real-data run of M0–M8c. It costs about 2× the synthetic suite, since the Superphénix stages run 33 groups.

## 6. Phase 4: back on the Mac

```sh
rm -rf docs/results_gpu/g4 export/colab_g4 && tar -xzf atome_colab_g4.tar.gz && make docs-bench
```

**Checks:**
- **Correctness:**
  - GPU tests green;
  - oracle parity within the gates;
  - S-curve parity reported;
  - no unexplained failed replicas;
  - the nominal `k_hot` on `JEFF-3.3` against the synthetic bundle (a difference is expected; its size goes into the report);
  - the BEPU σ(k) with `JEFF-3.3` covariances against the COMAC-V2 reference of ±756 pcm (ROADMAP M8c).
- **Targets:** the M8c rows of the table above. Device memory with the lanes allocated goes against the 90 GB plan (`lanes_vram_gib`). The ≥ 65 % GDDR7 bandwidth target needs CUPTI and is not measured yet.
- **Report:**
  - REVIEW §23 with the G4 numbers;
  - the M8c rows of the benchmark report (for the `.typ` owners): `m8c_bench/m8c_summary.csv`, fan charts, S-curve, CDFs.
- **Decision:** the timings against the M8c targets and the M10 speed targets decide between performance passes on M0–M8 and M9 first.

## 7. Risks

| Risk | Effect | Mitigation |
| :--- | :--- | :--- |
| OxCaml switch build fails or is slow on Colab | No Service A, no bundle | Built once in Phase 1 and its executable cached with the build caches; the G4 takes the finished bundle through `--jeff-bundle` and needs no Service A |
| `NJOY2016` and the Colab compiler (the README flags gcc 11.3) | No GENDF / `ERRORR` tapes | Build in Phase 1, print `gfortran --version`; fall back to `conda-forge::njoy2016` through the same micromamba |
| `ERRORR` MF35 needs a usable MF6/MT18 block | No χ covariance for a nuclide | Its MF33 and MF31 covariances still go in; the log names the nuclide |
| OpenMC library size against the runtime's local disk | Download or extraction fails | 0.4: check the size first (2.7 GB archive, several GB extracted); the pipeline prints the free space |
| Host RAM on the G4 VM for the S-curve lanes | Fewer lanes, more batches | The lanes are capped by half the host RAM automatically; the stage logs the lanes chosen |
| Colab session time limit | Run cut | `--mode gpu` packs whatever exists on exit, with the failing step in `SUMMARY.txt`; cached steps are skipped on rerun |
| GPU memory estimate too optimistic | Device out of memory | The lanes halve and the batch retries |
