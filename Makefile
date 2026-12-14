# Atome root Makefile (Zero Python)
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

# rustup installs cargo in $(CARGO_HOME)/bin (default ~/.cargo/bin). `make bootstrap` puts it there
# but cannot change the calling shell's PATH (a fresh Colab cell never has it), so every recipe
# gets that directory first.
export PATH := $(or $(CARGO_HOME),$(HOME)/.cargo)/bin:$(PATH)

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
GPU_BENCH_DIR ?= $(EXPORT_DIR)/gpu_bench
GPU_BENCH_LABEL ?= latest
GPU_BENCH_KERNELS ?= all
GPU_BENCH_ITERS ?= 20
GPU_BENCH_COMPARE ?=
GPU_SLOT ?= g4
PRECISION ?= standard
GPU_PRECISION ?= ultra
GPU_PHASE ?= all
GPU_DEVICE ?= 0
HEX_SUBDIV ?=
RZ_NR ?=
RZ_NZ ?=
PIN_SHELLS ?=
BURNUP_STEPS ?=
TRANSIENT_STEPS ?=
SCURVE_POINTS ?=
CRAM_ZONES ?=
K_TOL ?=
FLUX_TOL ?=
TH_TOL ?=
SKIP_VTK ?=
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
NHOT ?=
CRATE ?= atome-kernel
HARNESS ?=
OPENMC_PRESETS ?= all
OPENMC_MODE ?= hom
OPENMC_DIR ?=
SPX_PRESETS ?= cmp,c1d,nominal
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
ABS_GPU_BENCH_DIR := $(abspath $(GPU_BENCH_DIR))
ABS_PERF_OUT_DIR := $(abspath $(PERF_OUT_DIR))
ABS_BUNDLE := $(if $(BUNDLE),$(abspath $(BUNDLE)),)
COMMON_PREC_OVERRIDES := \
	$(if $(HEX_SUBDIV),--hex-subdiv "$(HEX_SUBDIV)",) \
	$(if $(SUBDIVISION),--subdivision "$(SUBDIVISION)",) \
	$(if $(NZ),--nz "$(NZ)",) \
	$(if $(RZ_NR),--rz-nr "$(RZ_NR)",) \
	$(if $(RZ_NZ),--rz-nz "$(RZ_NZ)",) \
	$(if $(PIN_SHELLS),--pin-shells "$(PIN_SHELLS)",) \
	$(if $(BURNUP_STEPS),--burnup-steps "$(BURNUP_STEPS)",) \
	$(if $(TRANSIENT_STEPS),--transient-steps "$(TRANSIENT_STEPS)",) \
	$(if $(SCURVE_POINTS),--scurve-points "$(SCURVE_POINTS)",) \
	$(if $(NHOT),--nhot "$(NHOT)",) \
	$(if $(CRAM_ZONES),--cram-zones "$(CRAM_ZONES)",) \
	$(if $(K_TOL),--k-tol "$(K_TOL)",) \
	$(if $(FLUX_TOL),--flux-tol "$(FLUX_TOL)",) \
	$(if $(TH_TOL),--th-tol "$(TH_TOL)",) \
	$(if $(filter 1 true yes,$(SKIP_VTK)),--skip-vtk,) \
	$(if $(filter 1 true yes,$(FULL_117K)),--full-117k,) \
	$(if $(filter 1 true yes,$(FAST)),--fast,)
PRECISION_ARGS := --precision "$(PRECISION)" $(COMMON_PREC_OVERRIDES)
GPU_PRECISION_ARGS := --precision "$(GPU_PRECISION)" $(COMMON_PREC_OVERRIDES)
SPX_CLI_FLAGS := $(PRECISION_ARGS) \
	$(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) \
	$(if $(SPX_PRESET),--preset "$(SPX_PRESET)",) \
	$(if $(filter 1 true yes,$(SECTOR120)),--sector120,)
ABS_OPENMC_DIR := $(if $(OPENMC_DIR),$(abspath $(OPENMC_DIR)),)
M8B_FLAGS := $(GPU_PRECISION_ARGS) \
	$(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) \
	--device "$(GPU_DEVICE)"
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
	portable-check cuda-check release-cuda cuda-probe cuda-verify-oracle m8b-bench report-assets-gpu pack-gpu-results docs-bench report-gpu bootstrap-dry-run bootstrap colab-jeff33-dry-run colab-jeff33 \
	docs-lint docs m0-m1-verify inspect-bundle verify-2g-kinf \
	viz-demo eigen-demo deplete-demo th-demo transient-demo kgh-bench demos uq-ensemble uq-ensemble-gpu m8c-bench m8c-bench-gpu m8c-g4-hero m8c-g4-hero-gpu m8c-replot m9-bench m9-bench-gpu \
	core-map openmc-tier1-decks emit-openmc-core spx-bench spx-ce-bench spx-ce-bench-gpu oecd-sfr-bench phenix-crw-bench m7a-scorecard m7b-bench m8a-bench dump-oracle \
	report-assets report \
	build-profiling profile profile-fast profile-detail profile-csv \
	profile-viz profile-eigen profile-deplete profile-th \
	profile-kernels profile-kernel perf-hotspots perf-counters perf-kernel-counters perf-asm profile-xctrace \
	profile-gpu gpu-bench gpu-bench-dry-run gpu-nsys gpu-ncu \
	check ci clean clean-opam clean-all

help: ## Show available Atome targets
	@printf "Atome build, verification, and simulation targets:\n"
	@awk 'BEGIN {FS = ":.*## "} /^##@ / {printf "\n%s:\n", substr($$0, 5)} /^[a-zA-Z0-9_.-]+:.*## / {printf "  %-20s %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@printf "\nVariables:\n  OUT_DIR=%s\n  RESULTS_DIR=%s\n  GPU_RESULTS_DIR=%s\n  GPU_SLOT=%s\n  PRECISION=%s  GPU_PRECISION=%s  GPU_DEVICE=%s\n  ORACLE_DIR=%s\n  PTX_CACHE_DIR=%s\n  BUNDLE=<dir>  SUBDIVISION=hex1|tri1|tri2  NZ=<N>  RZ_NR=<N>  RZ_NZ=<N>  PIN_SHELLS=NF,NC\n  BURNUP_STEPS=<N>  TRANSIENT_STEPS=<N>  SCURVE_POINTS=<N>  NHOT=<1..358>  CRAM_ZONES=<N>\n  K_TOL=<tol>  FLUX_TOL=<tol>  TH_TOL=<tol>  SKIP_VTK=1  SECTOR120=1  FAST=1  FULL_117K=1\n" "$(OUT_DIR)" "$(RESULTS_DIR)" "$(GPU_RESULTS_DIR)" "$(GPU_SLOT)" "$(PRECISION)" "$(GPU_PRECISION)" "$(GPU_DEVICE)" "$(ORACLE_DIR)" "$(PTX_CACHE_DIR)"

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
		opam switch create "$(SERVICE_A_DIR)" ocaml-variants.5.4.0+ox --no-install --repositories=ox,default --yes; \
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
docs-lint: ## Fail if Typst prose/captions contain unevaluated `#ident` inside backticks or `_"..."(` traps
	@perl -ne 'my $$l=$$.; while (/(`[^`\n]*`)/g) { if ($$1 =~ /#[a-zA-Z]/) { print STDERR "$$ARGV:$$l: raw Typst leak in backticks: $$1\n"; $$err=1; } } if (/_"[^"]+"\(/ ) { print STDERR "$$ARGV:$$l: Typst subscript-function-call trap (add space before parenthesis): $$&\n"; $$err=1; } END { exit($$err ? 1 : 0); }' $(DOCS_DIR)/main_*.typ

docs: docs-lint ## Compile ATOME-SPEC-01/02, ATOME-REPORT-01, ATOME-BENCH-01 & ATOME-GUIDE-01 PDFs to export/
	mkdir -p "$(EXPORT_DIR)"
	typst compile "$(DOCS_DIR)/main_physics.typ" "$(EXPORT_DIR)/main_physics.pdf"
	typst compile "$(DOCS_DIR)/main_numerics.typ" "$(EXPORT_DIR)/main_numerics.pdf"
	typst compile "$(DOCS_DIR)/main_results.typ" "$(EXPORT_DIR)/main_results.pdf"
	typst compile "$(DOCS_DIR)/main_benchmarks.typ" "$(EXPORT_DIR)/main_benchmarks.pdf"
	typst compile "$(DOCS_DIR)/main_guide.typ" "$(EXPORT_DIR)/main_guide.pdf"

docs-bench: docs-lint ## Compile export/main_results.pdf & export/main_benchmarks.pdf from docs/results{,_gpu}/
	mkdir -p "$(EXPORT_DIR)"
	typst compile "$(DOCS_DIR)/main_results.typ" "$(EXPORT_DIR)/main_results.pdf"
	typst compile "$(DOCS_DIR)/main_benchmarks.typ" "$(EXPORT_DIR)/main_benchmarks.pdf"

m0-m1-verify: ## Verify M0 Creusot/Kani contracts + M1 bundle/Doppler checks into $(OUT_DIR)/m0_m1 (optional BUNDLE)
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- m0-m1-verify "$(ABS_OUT_DIR)/m0_m1" $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",)

inspect-bundle: ## Inspect & SHA-256 verify a NuclearDataBundle (BUNDLE=<dir>)
	@test -n "$(strip $(ABS_BUNDLE))" || { echo "usage: make inspect-bundle BUNDLE=<bundle_dir>"; exit 2; }
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- inspect-bundle "$(ABS_BUNDLE)"

verify-2g-kinf: ## Verify analytic 2-group k_inf on a NuclearDataBundle (BUNDLE=<dir>)
	@test -n "$(strip $(ABS_BUNDLE))" || { echo "usage: make verify-2g-kinf BUNDLE=<bundle_dir>"; exit 2; }
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- verify-2g-kinf "$(ABS_BUNDLE)"

viz-demo: ## Run M2 viz-demo into $(OUT_DIR)/viz_demo (supports PRECISION & granular overrides)
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- viz-demo "$(ABS_OUT_DIR)/viz_demo" $(PRECISION_ARGS)

eigen-demo: ## Run M3 solve-eigen-demo into $(OUT_DIR)/eigen_demo (supports PRECISION & granular overrides)
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- solve-eigen-demo "$(ABS_OUT_DIR)/eigen_demo" $(PRECISION_ARGS)

UQ_MODE ?= fixed
UQ_BACKEND ?= gpu-batched
UQ_LANES ?= 32

uq-ensemble: ## M8c ensemble on the CPU into $(OUT_DIR)/uq_$(UQ_MODE) (UQ_MODE=fixed|critical|sweep)
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- uq-ensemble "$(ABS_OUT_DIR)/uq_$(UQ_MODE)" --mode $(UQ_MODE) --backend cpu $(PRECISION_ARGS)

uq-ensemble-gpu: ## M8c ensemble on CUDA into $(OUT_DIR)/uq_$(UQ_MODE)_$(UQ_BACKEND) (UQ_BACKEND=gpu|gpu-batched, UQ_LANES<=64)
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo run --release -p atome-cli --no-default-features --features cuda --locked -- uq-ensemble "$(ABS_OUT_DIR)/uq_$(UQ_MODE)_$(UQ_BACKEND)" --mode $(UQ_MODE) --backend $(UQ_BACKEND) --lanes $(UQ_LANES) $(PRECISION_ARGS)

M8C_STAGES ?= scurve,steady,transient
M8C_LANES ?= 32
G4_REGIME ?= a
G4_REPLICAS ?= 59
G4_LANES ?=
M9_CLUSTER ?= both

m9-bench: core-map ## Run M9 Tier 3 local explicit pin-mesh cutout benchmark into $(OUT_DIR)/m9_bench (M9_CLUSTER=ring4-scp-7sa|outer-scp-dimep-7sa|both)
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- m9-bench "$(ABS_OUT_DIR)/m9_bench" --cluster $(M9_CLUSTER) --backend cpu $(PRECISION_ARGS) $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",)

m9-bench-gpu: core-map ## Run M9 Tier 3 local explicit pin-mesh cutout benchmark on CUDA into $(OUT_DIR)/m9_bench
	mkdir -p "$(ABS_PTX_CACHE_DIR)"
	cd "$(SERVICE_B_DIR)" && ATOME_PTX_CACHE_DIR="$(ABS_PTX_CACHE_DIR)" $(KEEP_AWAKE) cargo run --release -p atome-cli --no-default-features --features cuda --locked -- m9-bench "$(ABS_OUT_DIR)/m9_bench" --cluster $(M9_CLUSTER) --backend gpu --device "$(GPU_DEVICE)" $(GPU_PRECISION_ARGS) $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",)

m8c-bench: ## M8c showcases on the CPU into $(OUT_DIR)/m8c_bench (M8C_STAGES=scurve,steady,transient; PRECISION=fast for a quick run; optional BUNDLE)
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- m8c-bench "$(ABS_OUT_DIR)/m8c_bench" --backend cpu --stages $(M8C_STAGES) --lanes $(M8C_LANES) $(PRECISION_ARGS) $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",)

m8c-bench-gpu: ## M8c showcases on CUDA into $(OUT_DIR)/m8c_bench_gpu (GPU_PRECISION tier, M8C_STAGES, M8C_LANES<=64; optional BUNDLE)
	mkdir -p "$(ABS_PTX_CACHE_DIR)"
	cd "$(SERVICE_B_DIR)" && ATOME_PTX_CACHE_DIR="$(ABS_PTX_CACHE_DIR)" $(KEEP_AWAKE) cargo run --release -p atome-cli --no-default-features --features cuda --locked -- m8c-bench "$(ABS_OUT_DIR)/m8c_bench_gpu" --backend gpu --stages $(M8C_STAGES) --lanes $(M8C_LANES) $(GPU_PRECISION_ARGS) $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",)

m8c-g4-hero: ## Run flagship M8c G4 hero simulation on CPU into $(OUT_DIR)/m8c_g4_hero (G4_REGIME=a|b|both, G4_REPLICAS=59, PRECISION)
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- m8c-g4-hero "$(ABS_OUT_DIR)/m8c_g4_hero" --regime $(G4_REGIME) --replicas $(G4_REPLICAS) $(if $(G4_LANES),--lanes $(G4_LANES),) --backend cpu $(PRECISION_ARGS) $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",)

m8c-g4-hero-gpu: ## Run flagship M8c G4 hero simulation on G4 CUDA (--strict-g4) into $(OUT_DIR)/m8c_g4_hero_gpu
	mkdir -p "$(ABS_PTX_CACHE_DIR)"
	cd "$(SERVICE_B_DIR)" && ATOME_PTX_CACHE_DIR="$(ABS_PTX_CACHE_DIR)" $(KEEP_AWAKE) cargo run --release -p atome-cli --no-default-features --features cuda --locked -- m8c-g4-hero "$(ABS_OUT_DIR)/m8c_g4_hero_gpu" --regime $(G4_REGIME) --replicas $(G4_REPLICAS) $(if $(G4_LANES),--lanes $(G4_LANES),) --backend gpu --device "$(GPU_DEVICE)" --ptx-cache "$(ABS_PTX_CACHE_DIR)" --strict-g4 $(GPU_PRECISION_ARGS) $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",)

m8c-replot: ## Redraw every M8c figure under $(GPU_RESULTS_DIR) (all slots and tiers) from its CSVs, e.g. after unpacking a GPU archive
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli --locked -- m8c-replot $(wildcard $(ABS_GPU_RESULTS_DIR)/*/m8c_bench $(ABS_GPU_RESULTS_DIR)/*/*/m8c_bench)

deplete-demo: ## Run M4 deplete-demo into $(OUT_DIR)/deplete_demo (supports PRECISION & granular overrides)
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- deplete-demo "$(ABS_OUT_DIR)/deplete_demo" $(PRECISION_ARGS)

th-demo: ## Run M5 th-demo into $(OUT_DIR)/th_demo (supports PRECISION & granular overrides)
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- th-demo "$(ABS_OUT_DIR)/th_demo" $(PRECISION_ARGS)

transient-demo: ## Run M6 transient-demo (null + $1.15 PCQM vs Direct BDF-2) into $(OUT_DIR)/transient_demo
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- transient-demo "$(ABS_OUT_DIR)/transient_demo" $(PRECISION_ARGS)

kgh-bench: ## Run M6 Superphenix KGH stationary feedback benchmark into $(OUT_DIR)/kgh_bench
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- kgh-bench "$(ABS_OUT_DIR)/kgh_bench" $(PRECISION_ARGS)

demos: viz-demo eigen-demo deplete-demo th-demo transient-demo kgh-bench ## Run all M2-M6 CLI demos into $(OUT_DIR)

##@ Full-Core SFR Validation, CUDA & Report
core-map: ## Export canonical 919-SA Superphenix CMP, nominal, and C1D JSON core maps to data/core_maps/
	mkdir -p "$(ROOT_DIR)/data/core_maps"
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- emit-core-map "$(ROOT_DIR)/data/core_maps/superphenix_919.json" --preset cmp
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- emit-core-map "$(ROOT_DIR)/data/core_maps/superphenix_919_nominal.json" --preset nominal
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- emit-core-map "$(ROOT_DIR)/data/core_maps/superphenix_919_c1d.json" --preset c1d

openmc-tier1-decks: ## Emit headless OpenMC Tier 1 XML decks (271/91/31-pin + Fig 6.20 + Fig 6.27C)
	mkdir -p "$(ABS_OUT_DIR)/openmc_tier1_decks"
	cd "$(SERVICE_A_DIR)" && $(DUNE_A) exec atome_service_a -- emit-openmc-tier1-decks "$(ABS_OUT_DIR)/openmc_tier1_decks"

emit-openmc-core: core-map ## Emit full-core 919-SA Superphenix OpenMC CE XML decks (OPENMC_PRESETS=all|cmp,c1d,nominal OPENMC_MODE=hom|het)
	mkdir -p "$(ABS_OUT_DIR)/openmc_core"
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- emit-openmc-core "$(ABS_OUT_DIR)/openmc_core" --preset "$(OPENMC_PRESETS)" --mode "$(OPENMC_MODE)" $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",)

spx-bench: core-map ## Run M7a 919-hex Superphenix Start-Up Part I (optional BUNDLE, SPX_PRESET=cmp|nominal|c1d, SUBDIVISION, NZ, SECTOR120=1, FAST=1)
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- spx-bench "$(ABS_OUT_DIR)/spx_bench" $(SPX_CLI_FLAGS)

spx-ce-bench: core-map ## Run M10 CMP/C1D/Nominal Superphenix & OpenMC CE C - E scorecard on CPU
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- spx-ce-bench "$(ABS_OUT_DIR)/spx_ce_bench" --presets "$(SPX_PRESETS)" --backend cpu $(PRECISION_ARGS) $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) $(if $(ABS_OPENMC_DIR),--openmc-dir "$(ABS_OPENMC_DIR)",)

spx-ce-bench-gpu: core-map ## Run M10 CMP/C1D/Nominal Superphenix & OpenMC CE C - E scorecard on CUDA GPU
	mkdir -p "$(ABS_PTX_CACHE_DIR)"
	cd "$(SERVICE_B_DIR)" && ATOME_PTX_CACHE_DIR="$(ABS_PTX_CACHE_DIR)" $(KEEP_AWAKE) cargo run --release -p atome-cli --no-default-features --features cuda --locked -- spx-ce-bench "$(ABS_OUT_DIR)/spx_ce_bench" --presets "$(SPX_PRESETS)" --backend gpu --device "$(GPU_DEVICE)" --ptx-cache "$(ABS_PTX_CACHE_DIR)" $(GPU_PRECISION_ARGS) $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) $(if $(ABS_OPENMC_DIR),--openmc-dir "$(ABS_OPENMC_DIR)",)

oecd-sfr-bench: ## Run M7a OECD/NEA SFR 3-core burnup benchmark (supports PRECISION & granular overrides)
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- oecd-sfr-bench "$(ABS_OUT_DIR)/oecd_sfr_bench" $(PRECISION_ARGS)

phenix-crw-bench: ## Run M7a Superphenix NRI & Phenix EOL CRW (ACLP on/off, supports PRECISION)
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- phenix-crw-bench "$(ABS_OUT_DIR)/phenix_crw_bench" $(PRECISION_ARGS)

m7a-scorecard: core-map ## Run full M7a benchmark matrix + SHA-256 scorecard (supports PRECISION, BUNDLE, SUBDIVISION, NZ, SECTOR120)
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- m7a-scorecard "$(ABS_OUT_DIR)/m7a_scorecard" $(SPX_CLI_FLAGS)

m7b-bench: core-map ## Run M7b Trigonal-Z NEM, 1G/2G odCMFD, 919-SA re-validation & rod-cusping suite
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- m7b-bench "$(ABS_OUT_DIR)/m7b_validation" $(PRECISION_ARGS)

m8a-bench: core-map ## Run M8a 546/186-subchannel DASSH mixing & 919-SA Tier 2a hot-SA zoom (NHOT=1..358, PRECISION)
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- m8a-bench "$(ABS_OUT_DIR)/m8a_bench" $(PRECISION_ARGS)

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

cuda-test-gpu: ## Run the GPU test suite on the attached CUDA device via scripts/gpu_bench --mode tests (cargo env, cache dirs); fails without a GPU
	$(KEEP_AWAKE) "$(ROOT_DIR)/scripts/gpu_bench" auto --mode tests

release-cuda: ## Build release CLI with isolated CUDA backend (--no-default-features --features cuda)
	cd "$(SERVICE_B_DIR)" && cargo build --release -p atome-cli --no-default-features --features cuda --locked

cuda-probe: ## Probe attached NVIDIA GPU, CUDA driver/NVRTC & ECC status (--features cuda)
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli --no-default-features --features cuda --locked -- cuda-probe

cuda-verify-oracle: ## Verify GPU SP3/CRAM-16/Tier-2b kernels against SHA-256 CPU oracle in $(ORACLE_DIR) (--features cuda)
	mkdir -p "$(ABS_PTX_CACHE_DIR)"
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli --no-default-features --features cuda --locked -- cuda-verify-oracle "$(ABS_ORACLE_DIR)" --ptx-cache "$(ABS_PTX_CACHE_DIR)" $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) --out "$(ABS_OUT_DIR)/cuda_oracle"

m8b-bench: ## Run M8b GPU SP3 CMFD + batched CRAM-16 + full-core Tier 2b TH into $(OUT_DIR)/m8b_bench (GPU_PRECISION=ultra)
	mkdir -p "$(ABS_PTX_CACHE_DIR)"
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli --no-default-features --features cuda --locked -- m8b-bench "$(ABS_OUT_DIR)/m8b_bench" --oracle-dir "$(ABS_ORACLE_DIR)" --ptx-cache "$(ABS_PTX_CACHE_DIR)" $(M8B_FLAGS)

report-assets-gpu: ## Run M0-M8c GPU suite or a phase into $(GPU_RESULTS_DIR)/$(GPU_SLOT) (GPU_PHASE=all|m0-m6|m7-m8a|m8b|m8c)
	mkdir -p "$(ABS_PTX_CACHE_DIR)" "$(ABS_GPU_RESULTS_DIR)/$(GPU_SLOT)"
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo run --release -p atome-cli --no-default-features --features cuda --locked -- report-assets-gpu "$(ABS_GPU_RESULTS_DIR)/$(GPU_SLOT)" $(if $(ORACLE_DIR),--oracle-dir "$(ABS_ORACLE_DIR)",) --ptx-cache "$(ABS_PTX_CACHE_DIR)" --device "$(GPU_DEVICE)" $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) $(GPU_PRECISION_ARGS) $(if $(filter-out all,$(GPU_PHASE)),--phase $(GPU_PHASE),) $(if $(M8C_REPORT_STAGES),--m8c-stages $(M8C_REPORT_STAGES),) $(if $(M8C_REPORT_REPLICAS),--m8c-replicas $(M8C_REPORT_REPLICAS),)

prune-results: ## Prune VTUs, duplicate GPU SVGs, and unreferenced raw CSVs from docs/results*
	"$(ROOT_DIR)/scripts/prune_results.sh"

pack-gpu-results: ## Archive $(GPU_RESULTS_DIR)/$(GPU_SLOT) into export/atome_gpu_$(GPU_SLOT).tar.gz for Colab transfer
	mkdir -p "$(EXPORT_DIR)"
	"$(ROOT_DIR)/scripts/prune_results.sh" --gpu-slot "$(ABS_GPU_RESULTS_DIR)/$(GPU_SLOT)"
	tar -czf "$(EXPORT_DIR)/atome_gpu_$(GPU_SLOT).tar.gz" -C "$(ABS_GPU_RESULTS_DIR)" "$(GPU_SLOT)"
	@printf "Packed %s -> export/atome_gpu_%s.tar.gz\nLocal unpack: tar -xzf atome_gpu_%s.tar.gz -C docs/results_gpu && make docs-bench\n" "$(GPU_RESULTS_DIR)/$(GPU_SLOT)" "$(GPU_SLOT)" "$(GPU_SLOT)"

report-gpu: report-assets-gpu docs-bench ## Run full M0-M8b GPU suite into $(GPU_RESULTS_DIR)/$(GPU_SLOT) and compile main_results.pdf & main_benchmarks.pdf

bootstrap-dry-run: ## Preview Linux x86_64 Blackwell bootstrap script (optional BOOTSTRAP_FLAGS=...)
	"$(ROOT_DIR)/scripts/blackwell_bootstrap.sh" --dry-run $(BOOTSTRAP_FLAGS)

bootstrap: ## Run Linux x86_64 Blackwell bootstrap script (optional BOOTSTRAP_FLAGS="--with-service-a --verify")
	"$(ROOT_DIR)/scripts/blackwell_bootstrap.sh" $(BOOTSTRAP_FLAGS)

COLAB_MODE ?= full

colab-dry-run: ## Preview one-shot Colab runner script (GPU_SLOT=t4|l4|a100|g4|h100|cpu GPU_PRECISION=ultra COLAB_MODE=full|m8b-only|gpu|jeff)
	"$(ROOT_DIR)/scripts/colab" "$(GPU_SLOT)" --precision "$(GPU_PRECISION)" --mode "$(COLAB_MODE)" --dry-run

bench-multi-gpu: ## Run apples-to-apples multi-GPU benchmark into docs/results_gpu/$(GPU_SLOT) (GPU_SLOT=l4|a100|g4|h100|auto GPU_PRECISION=standard)
	"$(ROOT_DIR)/scripts/bench_multi_gpu" "$(GPU_SLOT)" --precision "$(GPU_PRECISION)" $(BENCH_FLAGS)

colab-jeff33-dry-run: ## Preview zero-Python Colab High-RAM CPU JEFF-3.3 ECCO-33 + OpenMC pipeline
	"$(ROOT_DIR)/scripts/colab_jeff33_pipeline.sh" --dry-run

JEFF33_FLAGS ?= --fetch-endf --install-njoy --with-covariances --skip-openmc

colab-jeff33: ## Run the JEFF-3.3 ECCO-33 bundle pipeline on any Linux/Colab runtime, no GPU needed (needs Service A; add --install-openmc to JEFF33_FLAGS for the OpenMC Tier 1 decks; scripts/colab cpu --mode jeff does all of it)
	$(KEEP_AWAKE) "$(ROOT_DIR)/scripts/colab_jeff33_pipeline.sh" $(JEFF33_FLAGS)

report-assets: ## Regenerate $(RESULTS_DIR) SVG/CSV assets for ATOME-REPORT-01 (staged cleanly, supports PRECISION)
	rm -rf "$(EXPORT_DIR)/.report_assets_staging"
	mkdir -p "$(EXPORT_DIR)/.report_assets_staging" "$(ABS_RESULTS_DIR)"
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo run --release -p atome-cli $(CLI_FEATURES) --locked -- report-assets "$(EXPORT_DIR)/.report_assets_staging" $(PRECISION_ARGS)
	for d in "$(EXPORT_DIR)/.report_assets_staging"/*; do \
		[ -d "$$d" ] || continue; \
		name="$$(basename "$$d")"; \
		rm -rf "$(ABS_RESULTS_DIR)/$$name"; \
		cp -R "$$d" "$(ABS_RESULTS_DIR)/$$name"; \
	done
	if [ -f "$(EXPORT_DIR)/.report_assets_staging/precision_config.csv" ]; then \
		cp "$(EXPORT_DIR)/.report_assets_staging/precision_config.csv" "$(ABS_RESULTS_DIR)/precision_config.csv"; \
	fi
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

profile-gpu: ## Run GPU micro-benchmarks & 33G CMFD stage breakdown into $(GPU_BENCH_DIR)/$(GPU_SLOT)/$(GPU_BENCH_LABEL) (--features cuda)
	mkdir -p "$(ABS_PTX_CACHE_DIR)" "$(ABS_GPU_BENCH_DIR)/$(GPU_SLOT)/$(GPU_BENCH_LABEL)"
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli --no-default-features --features cuda --locked -- profile-gpu "$(ABS_GPU_BENCH_DIR)/$(GPU_SLOT)/$(GPU_BENCH_LABEL)" --kernels "$(GPU_BENCH_KERNELS)" --iters "$(GPU_BENCH_ITERS)" --device "$(GPU_DEVICE)" --ptx-cache "$(ABS_PTX_CACHE_DIR)" $(if $(GPU_BENCH_COMPARE),--compare "$(abspath $(GPU_BENCH_COMPARE))",)

gpu-bench: ## Run scripts/gpu_bench micro-kernel harness (GPU_SLOT=auto|t4|l4|a100|g4|h100 GPU_BENCH_LABEL=latest)
	"$(ROOT_DIR)/scripts/gpu_bench" "$(GPU_SLOT)" --mode micro --label "$(GPU_BENCH_LABEL)" --kernels "$(GPU_BENCH_KERNELS)" --iters "$(GPU_BENCH_ITERS)" --device "$(GPU_DEVICE)" $(if $(GPU_BENCH_COMPARE),--compare "$(GPU_BENCH_COMPARE)",)

gpu-bench-dry-run: ## Preview scripts/gpu_bench command sequence without executing
	"$(ROOT_DIR)/scripts/gpu_bench" "$(GPU_SLOT)" --mode micro --label "$(GPU_BENCH_LABEL)" --kernels "$(GPU_BENCH_KERNELS)" --iters "$(GPU_BENCH_ITERS)" --device "$(GPU_DEVICE)" $(if $(GPU_BENCH_COMPARE),--compare "$(GPU_BENCH_COMPARE)",) --dry-run

gpu-nsys: ## Profile GPU micro-benchmarks under Nsight Systems (nsys) into $(GPU_BENCH_DIR)/$(GPU_SLOT)/$(GPU_BENCH_LABEL)
	"$(ROOT_DIR)/scripts/gpu_bench" "$(GPU_SLOT)" --mode timeline --label "$(GPU_BENCH_LABEL)" --kernels "$(GPU_BENCH_KERNELS)" --iters "$(GPU_BENCH_ITERS)" --device "$(GPU_DEVICE)"

gpu-ncu: ## Collect Nsight Compute (ncu) hardware counters on focused kernel (GPU_BENCH_KERNELS=spmv)
	"$(ROOT_DIR)/scripts/gpu_bench" "$(GPU_SLOT)" --mode counters --label "$(GPU_BENCH_LABEL)" --kernels "$(GPU_BENCH_KERNELS)" --device "$(GPU_DEVICE)"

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
