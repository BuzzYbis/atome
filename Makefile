# Atome root Makefile (Zero Python)
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

ROOT_DIR := $(CURDIR)
SERVICE_A_DIR := $(ROOT_DIR)/service_a
SERVICE_B_DIR := $(ROOT_DIR)/service_b
DOCS_DIR := $(ROOT_DIR)/docs
EXPORT_DIR := $(ROOT_DIR)/export
RESULTS_DIR ?= $(DOCS_DIR)/results
OUT_DIR ?= $(EXPORT_DIR)/demos
PERF_OUT_DIR ?= $(EXPORT_DIR)/profile
ORACLE_DIR ?= $(EXPORT_DIR)/cpu_oracle
PTX_CACHE_DIR ?= $(EXPORT_DIR)/ptx_cache
GPU_RESULTS_DIR ?= $(DOCS_DIR)/results_gpu
GPU_SLOT ?= g4
CASE ?= eigen
SCALE ?= --fine
KERNEL ?= all
ITERS ?=
MIN_MS ?= 900
TRACE_TEMPLATE ?= CPU Counters
TOP ?= 25
SYM ?= apply_bwd
BUNDLE ?=
SUBDIVISION ?=
NZ ?=
SECTOR120 ?=
FAST ?=
FULL_117K ?=
NHOT ?= 7
CRATE ?= atome-kernel
HARNESS ?=
CMD ?=
BOOTSTRAP_FLAGS ?=
OPAM_INIT_FLAGS ?=
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  CLI_FEATURES ?=
else
  CLI_FEATURES ?= --no-default-features
endif
PROF_BIN := $(SERVICE_B_DIR)/target/profiling/atome-cli

ABS_OUT_DIR := $(abspath $(OUT_DIR))
ABS_RESULTS_DIR := $(abspath $(RESULTS_DIR))
ABS_ORACLE_DIR := $(abspath $(ORACLE_DIR))
ABS_PTX_CACHE_DIR := $(abspath $(PTX_CACHE_DIR))
ABS_GPU_RESULTS_DIR := $(abspath $(GPU_RESULTS_DIR))
ABS_PERF_OUT_DIR := $(abspath $(PERF_OUT_DIR))
ABS_BUNDLE := $(if $(BUNDLE),$(abspath $(BUNDLE)),)
SPX_CLI_FLAGS := $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) \
	$(if $(SUBDIVISION),--subdivision "$(SUBDIVISION)",) \
	$(if $(NZ),--nz "$(NZ)",) \
	$(if $(filter 1 true yes,$(SECTOR120)),--sector120,) \
	$(if $(filter 1 true yes,$(FAST)),--fast,)
M8B_FLAGS := $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) \
	$(if $(SUBDIVISION),--subdivision "$(SUBDIVISION)",) \
	$(if $(filter 1 true yes,$(FAST)),--fast,) \
	$(if $(filter 1 true yes,$(FULL_117K)),--full-117k,)
FAST_FLAG := $(if $(filter 1 true yes,$(FAST)),--fast,)
NHOT_FLAG := $(if $(NHOT),--nhot "$(NHOT)",)

# Long gates (Kani, Creusot, benchmark suites, report assets) hold a macOS
# no-sleep assertion while they run: an idle Mac otherwise suspends them
# between maintenance wakes (a ~2 min Kani gate took 48 min that way).
# Expands to nothing where caffeinate is absent (Linux CUDA host).
KEEP_AWAKE := $(if $(shell command -v caffeinate 2>/dev/null),caffeinate -is,)

ifneq ($(and $(wildcard $(SERVICE_A_DIR)/_opam),$(shell command -v opam 2>/dev/null)),)
  DUNE_A := opam exec --switch="$(SERVICE_A_DIR)" -- dune
else ifneq ($(shell command -v opam >/dev/null 2>&1 && opam var prefix >/dev/null 2>&1 && echo ok),)
  DUNE_A := opam exec -- dune
else
  DUNE_A := dune
endif

.PHONY: help all service-a service-a-setup service-a-cli build release release-portable \
	fmt fmt-check clippy lint \
	test-a test-b test-cross test creusot creusot-prove kani kani-harness verify \
	portable-check cuda-check release-cuda cuda-probe cuda-verify-oracle m8b-bench docs-gpu report-gpu bootstrap-dry-run bootstrap colab-jeff33-dry-run \
	docs inspect-bundle verify-2g-kinf \
	viz-demo eigen-demo deplete-demo th-demo transient-demo kgh-bench demos \
	core-map openmc-tier1-decks spx-bench oecd-sfr-bench phenix-crw-bench m7a-scorecard m7b-bench m8a-bench dump-oracle \
	report-assets report \
	build-profiling profile profile-fast profile-detail profile-csv \
	profile-viz profile-eigen profile-deplete profile-th \
	profile-kernels profile-kernel perf-hotspots perf-counters perf-kernel-counters perf-asm profile-xctrace \
	check ci clean clean-opam clean-all

help: ## Show available Atome targets
	@printf "Atome build, verification, and simulation targets:\n"
	@awk 'BEGIN {FS = ":.*## "} /^##@ / {printf "\n%s:\n", substr($$0, 5)} /^[a-zA-Z0-9_.-]+:.*## / {printf "  %-20s %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@printf "\nVariables:\n  OUT_DIR=%s\n  RESULTS_DIR=%s\n  GPU_RESULTS_DIR=%s\n  GPU_SLOT=%s\n  ORACLE_DIR=%s\n  PTX_CACHE_DIR=%s\n  BUNDLE=<dir>  SUBDIVISION=hex1|tri1  NZ=<N>  SECTOR120=1  NHOT=%s  FAST=1  FULL_117K=1\n" "$(OUT_DIR)" "$(RESULTS_DIR)" "$(GPU_RESULTS_DIR)" "$(GPU_SLOT)" "$(ORACLE_DIR)" "$(PTX_CACHE_DIR)" "$(NHOT)"

##@ Build & Environment
all: build docs ## Build Service A, Service B, and Typst PDFs

service-a-setup: ## Create/sync local OxCaml 5.4.0+ox opam switch in service_a/ (optional OPAM_INIT_FLAGS=...)
	@command -v opam >/dev/null 2>&1 || { echo "error: opam not found"; exit 1; }
	@if [ ! -d "$$HOME/.opam" ]; then \
		opam init --bare --yes $(OPAM_INIT_FLAGS); \
	fi
	@if [ ! -d "$$HOME/.opam/repo/ox" ] && ! opam repository list -s --all 2>/dev/null | grep -Fxq "ox"; then \
		opam repository add --dont-select ox git+https://github.com/oxcaml/opam-repository.git; \
	fi
	@if [ ! -d "$(SERVICE_A_DIR)/_opam" ]; then \
		opam switch create "$(SERVICE_A_DIR)" ocaml-variants.5.4.0+ox --repositories=ox,default --yes; \
	fi
	opam install --switch="$(SERVICE_A_DIR)" --yes --deps-only --with-test "$(SERVICE_A_DIR)"
	opam install --switch="$(SERVICE_A_DIR)" --yes ocamlformat.0.29.0+ox

service-a: ## Build Service A (OxCaml / Dune)
	cd "$(SERVICE_A_DIR)" && $(DUNE_A) build

service-a-cli: ## Run any Service A subcommand (CMD="<subcommand and args>")
	@test -n "$(strip $(CMD))" || { echo 'usage: make service-a-cli CMD="<subcommand and args>"'; exit 2; }
	cd "$(SERVICE_A_DIR)" && $(DUNE_A) exec atome_service_a -- $(CMD)

build: service-a ## Build Service A and Service B (debug)
	cd "$(SERVICE_B_DIR)" && cargo build --workspace $(CLI_FEATURES)

release: ## Build Service B release CLI (atome-cli, auto feature isolation)
	cd "$(SERVICE_B_DIR)" && cargo build --release -p atome-cli $(CLI_FEATURES) --locked

release-portable: ## Build portable CPU release CLI (native ISA, --no-default-features)
	cd "$(SERVICE_B_DIR)" && RUSTFLAGS="-C target-cpu=native $${RUSTFLAGS:-}" cargo build --release -p atome-cli --no-default-features --locked

##@ Lint & Format
fmt: ## Format Service A (dune fmt) and Service B (cargo fmt)
	cd "$(SERVICE_A_DIR)" && $(DUNE_A) fmt
	cd "$(SERVICE_B_DIR)" && cargo fmt --all

fmt-check: ## Check formatting across Service A (@fmt) and Service B (cargo fmt --check)
	cd "$(SERVICE_A_DIR)" && $(DUNE_A) build @fmt
	cd "$(SERVICE_B_DIR)" && cargo fmt --all -- --check

clippy: ## Run strict workspace Clippy (--all-targets -D warnings)
	cd "$(SERVICE_B_DIR)" && cargo clippy --workspace --all-targets -- -D warnings

lint: fmt-check clippy ## Run formatting checks and strict Clippy lints

##@ Test & Formal Verification
test-a: ## Run Service A unit and QCheck property tests
	cd "$(SERVICE_A_DIR)" && $(DUNE_A) runtest

test-b: ## Run Service B locked workspace tests
	cd "$(SERVICE_B_DIR)" && cargo test --workspace --locked

test-cross: service-a ## Run Service B tests with ATOME_SERVICE_A_BIN wired to Service A
	cd "$(SERVICE_B_DIR)" && ATOME_SERVICE_A_BIN="$(SERVICE_A_DIR)/_build/default/bin/main.exe" cargo test --workspace --locked

test: test-a test-b ## Run all Service A and Service B test suites

creusot: ## Replay Creusot formal proofs (atome-kernel)
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo creusot --replay -p atome-kernel

creusot-prove: ## Regenerate and prove Creusot goals (atome-kernel)
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo creusot -p atome-kernel

kani: ## Run Kani bounded model checks (atome-data and atome-kernel)
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo kani -p atome-data -j --output-format terse && $(KEEP_AWAKE) cargo kani -p atome-kernel -j --output-format terse

kani-harness: ## Run a single Kani harness (HARNESS=<name> [CRATE=atome-kernel])
	@test -n "$(strip $(HARNESS))" || { echo "usage: make kani-harness HARNESS=<harness_name> [CRATE=atome-kernel]"; exit 2; }
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo kani -p "$(CRATE)" --harness "$(HARNESS)"

verify: creusot kani ## Run Creusot replay and Kani bounded model checking

##@ Docs, Demos & Bundles
docs: ## Compile ATOME-SPEC-01/02, ATOME-REPORT-01, ATOME-REPORT-01-GPU & ATOME-GUIDE-01 PDFs to export/
	mkdir -p "$(EXPORT_DIR)"
	typst compile "$(DOCS_DIR)/main_physics.typ" "$(EXPORT_DIR)/main_physics.pdf"
	typst compile "$(DOCS_DIR)/main_numerics.typ" "$(EXPORT_DIR)/main_numerics.pdf"
	typst compile "$(DOCS_DIR)/main_results.typ" "$(EXPORT_DIR)/main_results.pdf"
	typst compile "$(DOCS_DIR)/main_result_gpu.typ" "$(EXPORT_DIR)/main_result_gpu.pdf"
	typst compile "$(DOCS_DIR)/main_guide.typ" "$(EXPORT_DIR)/main_guide.pdf"

docs-gpu: ## Compile export/main_result_gpu.pdf from docs/results_gpu/{m8a_bench,g4,h100}
	mkdir -p "$(EXPORT_DIR)"
	typst compile "$(DOCS_DIR)/main_result_gpu.typ" "$(EXPORT_DIR)/main_result_gpu.pdf"

inspect-bundle: ## Inspect & SHA-256 verify a NuclearDataBundle (BUNDLE=<dir>)
	@test -n "$(strip $(ABS_BUNDLE))" || { echo "usage: make inspect-bundle BUNDLE=<bundle_dir>"; exit 2; }
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- inspect-bundle "$(ABS_BUNDLE)"

verify-2g-kinf: ## Verify analytic 2-group k_inf on a NuclearDataBundle (BUNDLE=<dir>)
	@test -n "$(strip $(ABS_BUNDLE))" || { echo "usage: make verify-2g-kinf BUNDLE=<bundle_dir>"; exit 2; }
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- verify-2g-kinf "$(ABS_BUNDLE)"

viz-demo: ## Run M2 viz-demo into $(OUT_DIR)/viz_demo
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- viz-demo "$(ABS_OUT_DIR)/viz_demo"

eigen-demo: ## Run M3 solve-eigen-demo into $(OUT_DIR)/eigen_demo
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- solve-eigen-demo "$(ABS_OUT_DIR)/eigen_demo"

deplete-demo: ## Run M4 deplete-demo into $(OUT_DIR)/deplete_demo
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- deplete-demo "$(ABS_OUT_DIR)/deplete_demo"

th-demo: ## Run M5 th-demo into $(OUT_DIR)/th_demo
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- th-demo "$(ABS_OUT_DIR)/th_demo"

transient-demo: ## Run M6 transient-demo (null + $1.15 PCQM vs Direct BDF-2) into $(OUT_DIR)/transient_demo
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- transient-demo "$(ABS_OUT_DIR)/transient_demo"

kgh-bench: ## Run M6 Superphenix KGH stationary feedback benchmark into $(OUT_DIR)/kgh_bench
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- kgh-bench "$(ABS_OUT_DIR)/kgh_bench"

demos: viz-demo eigen-demo deplete-demo th-demo transient-demo kgh-bench ## Run all M2-M6 CLI demos into $(OUT_DIR)

##@ Full-Core SFR Validation, CUDA & Report
core-map: ## Export canonical 919-SA Superphenix JSON core map to data/core_maps/superphenix_919.json
	mkdir -p "$(ROOT_DIR)/data/core_maps"
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- emit-core-map "$(ROOT_DIR)/data/core_maps/superphenix_919.json"

openmc-tier1-decks: ## Emit headless OpenMC Tier 1 XML decks (271/91/31-pin + Fig 6.20 + Fig 6.27C)
	mkdir -p "$(ABS_OUT_DIR)/openmc_tier1_decks"
	cd "$(SERVICE_A_DIR)" && $(DUNE_A) exec atome_service_a -- emit-openmc-tier1-decks "$(ABS_OUT_DIR)/openmc_tier1_decks"

spx-bench: core-map ## Run M7a 919-hex Superphenix Start-Up Part I (optional BUNDLE, SUBDIVISION, NZ, SECTOR120=1, FAST=1)
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- spx-bench "$(ABS_OUT_DIR)/spx_bench" $(SPX_CLI_FLAGS)

oecd-sfr-bench: ## Run M7a OECD/NEA SFR 3-core burnup benchmark (optional FAST=1)
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- oecd-sfr-bench "$(ABS_OUT_DIR)/oecd_sfr_bench" $(FAST_FLAG)

phenix-crw-bench: ## Run M7a Superphenix NRI & Phenix EOL CRW (ACLP on/off, optional FAST=1)
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- phenix-crw-bench "$(ABS_OUT_DIR)/phenix_crw_bench" $(FAST_FLAG)

m7a-scorecard: core-map ## Run full M7a benchmark matrix + SHA-256 scorecard (optional BUNDLE, SUBDIVISION, NZ, SECTOR120=1, FAST=1)
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- m7a-scorecard "$(ABS_OUT_DIR)/m7a_scorecard" $(SPX_CLI_FLAGS)

m7b-bench: core-map ## Run M7b Trigonal-Z NEM, 1G/2G odCMFD, 919-SA re-validation & rod-cusping suite (optional FAST=1)
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- m7b-bench "$(ABS_OUT_DIR)/m7b_validation" $(FAST_FLAG)

m8a-bench: core-map ## Run M8a 546/186-subchannel DASSH mixing & 919-SA Tier 2a hot-SA zoom (optional NHOT=1..7, FAST=1)
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- m8a-bench "$(ABS_OUT_DIR)/m8a_bench" $(NHOT_FLAG) $(FAST_FLAG)

dump-oracle: core-map ## Export SHA-256-sealed CPU-oracle golden parity fixtures into $(ORACLE_DIR) (optional FAST=1)
	mkdir -p "$(ABS_ORACLE_DIR)"
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- dump-oracle "$(ABS_ORACLE_DIR)" $(FAST_FLAG)

portable-check: ## Verify zero-macOS zero-CUDA portable CPU build (--no-default-features)
	cd "$(SERVICE_B_DIR)" && cargo check -p atome-cli --no-default-features --locked
	cd "$(SERVICE_B_DIR)" && cargo clippy -p atome-cli --no-default-features --all-targets -- -D warnings

cuda-check: ## Verify isolated Blackwell CUDA feature build, Clippy & unit tests (--no-default-features --features cuda)
	cd "$(SERVICE_B_DIR)" && cargo check -p atome-cli --no-default-features --features cuda --locked
	cd "$(SERVICE_B_DIR)" && cargo clippy -p atome-cli --no-default-features --features cuda --all-targets -- -D warnings
	cd "$(SERVICE_B_DIR)" && cargo test -p atome-cli --no-default-features --features cuda cuda_feature_gate --locked
	cd "$(SERVICE_B_DIR)/crates/atome-cuda" && cargo clippy --all-targets --features cuda -- -D warnings
	cd "$(SERVICE_B_DIR)/crates/atome-cuda" && cargo test --features cuda

release-cuda: ## Build release CLI with isolated CUDA backend (--no-default-features --features cuda)
	cd "$(SERVICE_B_DIR)" && cargo build --release -p atome-cli --no-default-features --features cuda --locked

cuda-probe: ## Probe attached NVIDIA GPU, CUDA driver/NVRTC & ECC status (--features cuda)
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli --no-default-features --features cuda --locked -- cuda-probe

cuda-verify-oracle: ## Verify GPU SP3/CRAM-16/Tier-2b kernels against SHA-256 CPU oracle in $(ORACLE_DIR) (--features cuda)
	mkdir -p "$(ABS_PTX_CACHE_DIR)"
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli --no-default-features --features cuda --locked -- cuda-verify-oracle "$(ABS_ORACLE_DIR)" --ptx-cache "$(ABS_PTX_CACHE_DIR)" $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) --out "$(ABS_OUT_DIR)/cuda_oracle"

m8b-bench: ## Run M8b Blackwell GPU SP3 + CRAM-16 (2,048 zones) + full-core Tier 2b TH into $(OUT_DIR)/m8b_bench (optional FAST=1, FULL_117K=1)
	mkdir -p "$(ABS_PTX_CACHE_DIR)"
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli --no-default-features --features cuda --locked -- m8b-bench "$(ABS_OUT_DIR)/m8b_bench" --oracle-dir "$(ABS_ORACLE_DIR)" --ptx-cache "$(ABS_PTX_CACHE_DIR)" $(M8B_FLAGS)

report-gpu: ## Run M8b into $(GPU_RESULTS_DIR)/$(GPU_SLOT) (GPU_SLOT=l4|g4|h100, FULL_117K=1) and compile export/main_result_gpu.pdf
	mkdir -p "$(ABS_PTX_CACHE_DIR)" "$(ABS_GPU_RESULTS_DIR)/$(GPU_SLOT)" "$(EXPORT_DIR)"
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli --no-default-features --features cuda --locked -- m8b-bench "$(ABS_GPU_RESULTS_DIR)/$(GPU_SLOT)" --oracle-dir "$(ABS_ORACLE_DIR)" --ptx-cache "$(ABS_PTX_CACHE_DIR)" $(M8B_FLAGS)
	typst compile "$(DOCS_DIR)/main_result_gpu.typ" "$(EXPORT_DIR)/main_result_gpu.pdf"

bootstrap-dry-run: ## Preview Linux x86_64 Blackwell bootstrap script (optional BOOTSTRAP_FLAGS=...)
	"$(ROOT_DIR)/scripts/blackwell_bootstrap.sh" --dry-run $(BOOTSTRAP_FLAGS)

bootstrap: ## Run Linux x86_64 Blackwell bootstrap script (optional BOOTSTRAP_FLAGS="--with-service-a --verify")
	"$(ROOT_DIR)/scripts/blackwell_bootstrap.sh" $(BOOTSTRAP_FLAGS)

colab-jeff33-dry-run: ## Preview zero-Python Colab High-RAM CPU JEFF-3.3 ECCO-33 + OpenMC pipeline
	"$(ROOT_DIR)/scripts/colab_jeff33_pipeline.sh" --dry-run

report-assets: ## Regenerate $(RESULTS_DIR) SVG/CSV assets for ATOME-REPORT-01 (staged cleanly)
	rm -rf "$(EXPORT_DIR)/.report_assets_staging"
	mkdir -p "$(EXPORT_DIR)/.report_assets_staging" "$(ABS_RESULTS_DIR)"
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- report-assets "$(EXPORT_DIR)/.report_assets_staging"
	for d in "$(EXPORT_DIR)/.report_assets_staging"/*; do \
		[ -d "$$d" ] || continue; \
		name="$$(basename "$$d")"; \
		rm -rf "$(ABS_RESULTS_DIR)/$$name"; \
		cp -R "$$d" "$(ABS_RESULTS_DIR)/$$name"; \
	done
	rm -rf "$(EXPORT_DIR)/.report_assets_staging"

report: report-assets ## Regenerate report assets and compile export/main_results.pdf & main_guide.pdf
	mkdir -p "$(EXPORT_DIR)"
	typst compile "$(DOCS_DIR)/main_results.typ" "$(EXPORT_DIR)/main_results.pdf"
	typst compile "$(DOCS_DIR)/main_guide.typ" "$(EXPORT_DIR)/main_guide.pdf"

##@ Profiling
build-profiling: ## Build opt-level=3 + DWARF + frame-pointers binary for profiling
	cd "$(SERVICE_B_DIR)" && RUSTFLAGS="-C force-frame-pointers=yes $${RUSTFLAGS:-}" cargo build --profile profiling -p atome-cli $(CLI_FEATURES) --locked

profile: build-profiling ## Run pure-Rust stage profiler across all fine M2-M5 cases
	"$(PROF_BIN)" profile all --fine

profile-fast: build-profiling ## Run fast smoke stage profile across all M2-M5 cases
	"$(PROF_BIN)" profile all --fast

profile-detail: build-profiling ## Run stage + low-level branch breakdown (CASE=all|viz|eigen|deplete|th SCALE=--fine|--fast)
	"$(PROF_BIN)" profile "$(CASE)" $(SCALE) --detail

profile-csv: build-profiling ## Export stage breakdown CSV to $(PERF_OUT_DIR)/stages_$(CASE).csv
	mkdir -p "$(ABS_PERF_OUT_DIR)"
	"$(PROF_BIN)" profile "$(CASE)" $(SCALE) --detail --csv "$(ABS_PERF_OUT_DIR)/stages_$(CASE).csv"

profile-viz: build-profiling ## Profile M2 fixed-source SP3 HexZ + RZ solves
	"$(PROF_BIN)" profile viz --fine --detail

profile-eigen: build-profiling ## Profile fine M3 3D Hex-Z eigen + discrete adjoint solve
	"$(PROF_BIN)" profile eigen --fine --detail

profile-deplete: build-profiling ## Profile fine M4 coupled burnup cycle (48 CE/LI steps)
	"$(PROF_BIN)" profile deplete --fine --detail

profile-th: build-profiling ## Profile fine M5 coupled Anderson TH + neutronics equilibrium
	"$(PROF_BIN)" profile th --fine --detail

profile-kernels: build-profiling ## Run all isolated micro-kernel benchmarks (SCALE=--fine|--fast)
	"$(PROF_BIN)" profile kernel all $(SCALE)

profile-kernel: build-profiling ## Benchmark one micro-kernel (KERNEL=spmv|ic0|pcg|tdma|bondarenko|cram [ITERS=N])
	"$(PROF_BIN)" profile kernel "$(KERNEL)" $(SCALE) $(if $(ITERS),--iters $(ITERS),)

perf-hotspots: build-profiling ## OS callstack hotspot + line profiler (macOS xctrace/atos or Linux perf record/report)
	mkdir -p "$(ABS_PERF_OUT_DIR)"
ifeq ($(UNAME_S),Darwin)
	rm -rf "$(ABS_PERF_OUT_DIR)/hotspots_$(CASE).trace"
	xcrun xctrace record --template 'Time Profiler' --no-prompt --output "$(ABS_PERF_OUT_DIR)/hotspots_$(CASE).trace" --launch -- "$(PROF_BIN)" profile "$(CASE)" $(SCALE) >/dev/null
	xcrun xctrace export --input "$(ABS_PERF_OUT_DIR)/hotspots_$(CASE).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="time-profile"]' > "$(ABS_PERF_OUT_DIR)/hotspots_$(CASE).xml"
	"$(PROF_BIN)" profile analyze-xctrace "$(ABS_PERF_OUT_DIR)/hotspots_$(CASE).xml" --binary "$(PROF_BIN)" --top "$(TOP)" --lines
else
	perf record -F 999 -g --call-graph dwarf -o "$(ABS_PERF_OUT_DIR)/perf_$(CASE).data" -- "$(PROF_BIN)" profile "$(CASE)" $(SCALE)
	perf report -i "$(ABS_PERF_OUT_DIR)/perf_$(CASE).data" --stdio --no-children --percent-limit 0.5 | sed -n '1,90p'
endif

perf-counters: build-profiling ## Hardware PMU counters, IPC, CPU load & stalls (macOS xctrace or Linux perf stat)
	mkdir -p "$(ABS_PERF_OUT_DIR)"
ifeq ($(UNAME_S),Darwin)
	rm -rf "$(ABS_PERF_OUT_DIR)/counters_$(CASE).trace"
	xcrun xctrace record --template '$(TRACE_TEMPLATE)' --no-prompt --output "$(ABS_PERF_OUT_DIR)/counters_$(CASE).trace" --launch -- "$(PROF_BIN)" profile "$(CASE)" $(SCALE) >/dev/null
	xcrun xctrace export --input "$(ABS_PERF_OUT_DIR)/counters_$(CASE).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="time-profile"]' > "$(ABS_PERF_OUT_DIR)/counters_tp_$(CASE).xml"
	xcrun xctrace export --input "$(ABS_PERF_OUT_DIR)/counters_$(CASE).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="MetricAggregationForProcess"]' > "$(ABS_PERF_OUT_DIR)/counters_pmu_$(CASE).xml" 2>/dev/null || : > "$(ABS_PERF_OUT_DIR)/counters_pmu_$(CASE).xml"
	xcrun xctrace export --input "$(ABS_PERF_OUT_DIR)/counters_$(CASE).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="ProcessCPUUsage"]' > "$(ABS_PERF_OUT_DIR)/counters_cpu_$(CASE).xml" 2>/dev/null || : > "$(ABS_PERF_OUT_DIR)/counters_cpu_$(CASE).xml"
	xcrun xctrace export --input "$(ABS_PERF_OUT_DIR)/counters_$(CASE).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="CoreTypeByProcess"]' > "$(ABS_PERF_OUT_DIR)/counters_core_$(CASE).xml" 2>/dev/null || : > "$(ABS_PERF_OUT_DIR)/counters_core_$(CASE).xml"
	xcrun xctrace export --input "$(ABS_PERF_OUT_DIR)/counters_$(CASE).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="kdebug-counters-with-time-sample"]' > "$(ABS_PERF_OUT_DIR)/counters_pmc_$(CASE).xml" 2>/dev/null || : > "$(ABS_PERF_OUT_DIR)/counters_pmc_$(CASE).xml"
	xcrun xctrace export --input "$(ABS_PERF_OUT_DIR)/counters_$(CASE).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="CountingModeSamples"]' > "$(ABS_PERF_OUT_DIR)/counters_stalls_$(CASE).xml" 2>/dev/null || : > "$(ABS_PERF_OUT_DIR)/counters_stalls_$(CASE).xml"
	"$(PROF_BIN)" profile analyze-xctrace "$(ABS_PERF_OUT_DIR)/counters_tp_$(CASE).xml" \
		--counters "$(ABS_PERF_OUT_DIR)/counters_pmu_$(CASE).xml" \
		--cpu-usage "$(ABS_PERF_OUT_DIR)/counters_cpu_$(CASE).xml" \
		--core-type "$(ABS_PERF_OUT_DIR)/counters_core_$(CASE).xml" \
		--pmc "$(ABS_PERF_OUT_DIR)/counters_pmc_$(CASE).xml" \
		--stalls "$(ABS_PERF_OUT_DIR)/counters_stalls_$(CASE).xml" \
		--binary "$(PROF_BIN)" --top "$(TOP)" --lines
else
	perf stat -e cycles,instructions,cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses,branch-instructions,branch-misses -- "$(PROF_BIN)" profile "$(CASE)" $(SCALE)
endif

perf-kernel-counters: build-profiling ## Micro-kernel hardware counters & CPU load (KERNEL=spmv|ic0|pcg|tdma|bondarenko|cram [MIN_MS=900])
	mkdir -p "$(ABS_PERF_OUT_DIR)"
ifeq ($(UNAME_S),Darwin)
	rm -rf "$(ABS_PERF_OUT_DIR)/kcnt_$(KERNEL).trace"
	xcrun xctrace record --template '$(TRACE_TEMPLATE)' --no-prompt --output "$(ABS_PERF_OUT_DIR)/kcnt_$(KERNEL).trace" --launch -- "$(PROF_BIN)" profile kernel "$(KERNEL)" $(SCALE) $(if $(ITERS),--iters $(ITERS),--min-ms $(MIN_MS))
	xcrun xctrace export --input "$(ABS_PERF_OUT_DIR)/kcnt_$(KERNEL).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="time-profile"]' > "$(ABS_PERF_OUT_DIR)/kcnt_tp_$(KERNEL).xml"
	xcrun xctrace export --input "$(ABS_PERF_OUT_DIR)/kcnt_$(KERNEL).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="MetricAggregationForProcess"]' > "$(ABS_PERF_OUT_DIR)/kcnt_pmu_$(KERNEL).xml" 2>/dev/null || : > "$(ABS_PERF_OUT_DIR)/kcnt_pmu_$(KERNEL).xml"
	xcrun xctrace export --input "$(ABS_PERF_OUT_DIR)/kcnt_$(KERNEL).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="ProcessCPUUsage"]' > "$(ABS_PERF_OUT_DIR)/kcnt_cpu_$(KERNEL).xml" 2>/dev/null || : > "$(ABS_PERF_OUT_DIR)/kcnt_cpu_$(KERNEL).xml"
	xcrun xctrace export --input "$(ABS_PERF_OUT_DIR)/kcnt_$(KERNEL).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="CoreTypeByProcess"]' > "$(ABS_PERF_OUT_DIR)/kcnt_core_$(KERNEL).xml" 2>/dev/null || : > "$(ABS_PERF_OUT_DIR)/kcnt_core_$(KERNEL).xml"
	xcrun xctrace export --input "$(ABS_PERF_OUT_DIR)/kcnt_$(KERNEL).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="kdebug-counters-with-time-sample"]' > "$(ABS_PERF_OUT_DIR)/kcnt_pmc_$(KERNEL).xml" 2>/dev/null || : > "$(ABS_PERF_OUT_DIR)/kcnt_pmc_$(KERNEL).xml"
	xcrun xctrace export --input "$(ABS_PERF_OUT_DIR)/kcnt_$(KERNEL).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="CountingModeSamples"]' > "$(ABS_PERF_OUT_DIR)/kcnt_stalls_$(KERNEL).xml" 2>/dev/null || : > "$(ABS_PERF_OUT_DIR)/kcnt_stalls_$(KERNEL).xml"
	"$(PROF_BIN)" profile analyze-xctrace "$(ABS_PERF_OUT_DIR)/kcnt_tp_$(KERNEL).xml" \
		--counters "$(ABS_PERF_OUT_DIR)/kcnt_pmu_$(KERNEL).xml" \
		--cpu-usage "$(ABS_PERF_OUT_DIR)/kcnt_cpu_$(KERNEL).xml" \
		--core-type "$(ABS_PERF_OUT_DIR)/kcnt_core_$(KERNEL).xml" \
		--pmc "$(ABS_PERF_OUT_DIR)/kcnt_pmc_$(KERNEL).xml" \
		--stalls "$(ABS_PERF_OUT_DIR)/kcnt_stalls_$(KERNEL).xml" \
		--binary "$(PROF_BIN)" --top "$(TOP)" --lines
else
	perf stat -e cycles,instructions,cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses,branch-instructions,branch-misses -- "$(PROF_BIN)" profile kernel "$(KERNEL)" $(SCALE) $(if $(ITERS),--iters $(ITERS),--min-ms $(MIN_MS))
endif

perf-asm: build-profiling ## Disassemble hot symbol SYM=... with source lines (llvm-objdump + rustup llvm-tools)
	@SYSROOT="$$(rustc --print sysroot)"; HOST="$$(rustc -vV | awk '/^host:/{print $$2}')"; \
	LLVM_BIN="$$SYSROOT/lib/rustlib/$$HOST/bin"; \
	if [ -x "$$LLVM_BIN/llvm-nm" ] && [ -x "$$LLVM_BIN/llvm-objdump" ]; then \
		RANGES="$$( "$$LLVM_BIN/llvm-nm" --defined-only --numeric-sort "$(PROF_BIN)" | c++filt | awk -v pat="$(SYM)" 'NF>=3 {a[NR]=$$1; n[NR]=substr($$0, index($$0,$$3))} END {c=0; for(i=1;i<=NR;i++) if(n[i] ~ pat && a[i] ~ /^[0-9a-fA-F]+$$/){stop=""; for(j=i+1;j<=NR;j++) if(a[j] ~ /^[0-9a-fA-F]+$$/ && a[j]!=a[i]){stop=a[j]; break}; if(stop=="") continue; print "0x"a[i], "0x"stop; c++; if(c>=2) break}}' )"; \
		if [ -z "$$RANGES" ]; then echo "No symbol matching '$(SYM)' found in $(PROF_BIN)"; exit 1; fi; \
		echo "$$RANGES" | while read -r START STOP; do \
			"$$LLVM_BIN/llvm-objdump" -d --start-address="$$START" --stop-address="$$STOP" --demangle --source --line-numbers "$(PROF_BIN)" | sed -n '1,100p'; \
		done; \
	else \
		objdump -d -C "$(PROF_BIN)" | sed -n '1,120p'; \
	fi

profile-xctrace: build-profiling ## Save GUI Instruments Time Profiler trace into $(PERF_OUT_DIR)/
	mkdir -p "$(ABS_PERF_OUT_DIR)"
	rm -rf "$(ABS_PERF_OUT_DIR)/profile_$(CASE).trace"
	xcrun xctrace record --template 'Time Profiler' --no-prompt --output "$(ABS_PERF_OUT_DIR)/profile_$(CASE).trace" --launch -- "$(PROF_BIN)" profile "$(CASE)" $(SCALE)

##@ CI & Maintenance
check: fmt-check clippy test creusot ## Fast pre-push gate (fmt, clippy, tests, Creusot replay)

ci: ## Run full zero-Python CI pipeline (./scripts/ci.sh)
	"$(ROOT_DIR)/scripts/ci.sh"

clean: ## Clean dune, cargo, and all contents inside export/
	@if [ -d "$(SERVICE_A_DIR)/_opam" ] || command -v dune >/dev/null 2>&1; then \
		cd "$(SERVICE_A_DIR)" && $(DUNE_A) clean; \
	fi
	rm -rf "$(SERVICE_A_DIR)/_build"
	cd "$(SERVICE_B_DIR)" && cargo clean
	if [ -d "$(EXPORT_DIR)" ]; then find "$(EXPORT_DIR)" -mindepth 1 -maxdepth 1 -exec rm -rf {} +; fi
	rm -rf "$(ABS_OUT_DIR)" "$(ABS_PERF_OUT_DIR)"

clean-opam: ## Run non-destructive opam clean on the local Service A switch (caches/logs/build dirs only)
	@if command -v opam >/dev/null 2>&1 && opam switch list -s 2>/dev/null | grep -Fxq "$(SERVICE_A_DIR)"; then \
		opam clean --switch="$(SERVICE_A_DIR)" --switch-cleanup --logs --download-cache; \
	elif command -v opam >/dev/null 2>&1; then \
		opam clean --logs --download-cache; \
	fi

clean-all: clean clean-opam ## Clean dune, cargo, export/ contents, and opam caches (keeps switch installed)
