# SPDX-License-Identifier: MIT
# Atome root Makefile
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

# rustup installs cargo in $(CARGO_HOME)/bin (default ~/.cargo/bin). `make bootstrap` puts it there
# but cannot change the calling shell's PATH (a fresh Colab cell never has it), so every recipe
# gets that directory first.
export PATH := $(or $(CARGO_HOME),$(HOME)/.cargo)/bin:$(PATH)

# ---------------------------------------------------------------------------
# Paths & Environment
# ---------------------------------------------------------------------------
ROOT_DIR        := $(CURDIR)
SERVICE_A_DIR   := $(ROOT_DIR)/service_a
SERVICE_B_DIR   := $(ROOT_DIR)/service_b
DOCS_DIR        := $(ROOT_DIR)/docs
EXPORT_DIR      := $(ROOT_DIR)/export
RESULTS_DIR     ?= $(DOCS_DIR)/results
GPU_RESULTS_DIR ?= $(DOCS_DIR)/results_gpu
OUT_DIR         ?= $(EXPORT_DIR)/demos
PERF_OUT_DIR    ?= $(EXPORT_DIR)/profile
ORACLE_DIR      ?= $(EXPORT_DIR)/cpu_oracle
PTX_CACHE_DIR   ?= $(EXPORT_DIR)/ptx_cache
GPU_BENCH_DIR   ?= $(EXPORT_DIR)/gpu_bench
PROF_BIN        := $(SERVICE_B_DIR)/target/profiling/atome-cli

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  CLI_FEATURES ?=
else
  CLI_FEATURES ?= --no-default-features
endif

# Hold a macOS no-sleep assertion on long targets (expands to nothing on Linux).
KEEP_AWAKE := $(if $(shell command -v caffeinate 2>/dev/null),caffeinate -is,)

ifneq ($(and $(wildcard $(SERVICE_A_DIR)/_opam),$(shell command -v opam 2>/dev/null)),)
  DUNE_A := opam exec --switch="$(SERVICE_A_DIR)" -- dune
else ifneq ($(shell command -v opam >/dev/null 2>&1 && opam var prefix >/dev/null 2>&1 && echo ok),)
  DUNE_A := opam exec -- dune
else
  DUNE_A := dune
endif

# ---------------------------------------------------------------------------
# Main Workflow Configuration
# ---------------------------------------------------------------------------
# Auto-detect local JEFF-3.3 bundle for 3D full-core drivers when BUNDLE is unset.
DEFAULT_JEFF_BUNDLE := $(if $(wildcard $(EXPORT_DIR)/v23/best_opt2a/cmp_branched_33g_cov/manifest.json),$(EXPORT_DIR)/v23/best_opt2a/cmp_branched_33g_cov,$(if $(wildcard $(EXPORT_DIR)/colab_jeff/jeff33_bundle/manifest.json),$(EXPORT_DIR)/colab_jeff/jeff33_bundle,))

BUNDLE           ?=
JEFF_BUNDLE      ?=
JEFF_MODE        ?= auto
JEFF33_FLAGS     ?= --fetch-endf --install-njoy --with-covariances --skip-openmc

CPU_SUITE        ?= all
NEM_TOL          ?= precision
NEM_TRI1         ?= 1
NEM_DIAG         ?=
NEM_PROFILE      ?= 0
NEM_TL           ?=

GPU_SUITE        ?= all
GPU_SLOT         ?= g4
TEST_GPU_SLOT    ?= auto
GPU_DEVICE       ?= 0
GPU_PRECISION    ?= ultra
GPU_PHASE        ?= all
COLAB_MODE       ?= gpu
COLAB_FLAGS      ?=

PRECISION        ?= standard
SPX_PRESET       ?=
SPX_PRESETS      ?= cmp,c1d,nominal
SUBDIVISION      ?=
NZ               ?=
DEP_STEPS        ?=
DEP_EFPD         ?=
DEP_NUCLIDES     ?=
DEP_SOLVER       ?=
TRANS_SCENARIO   ?=
TRANS_T_END      ?=
BEPU_STAGES      ?= scurve,steady,transient
BEPU_LANES       ?= 32
BEPU_REPLICAS    ?= 59
G4_REGIME        ?= a
G4_REPLICAS      ?= 93
G4_LANES         ?=
CUTOUT_CLUSTER   ?= both
UQ_MODE          ?= fixed
UQ_BACKEND       ?= gpu-batched
UQ_LANES         ?= 32
BACKEND          ?=
M8C_REPORT_STAGES ?=
M8C_REPORT_REPLICAS ?=
OPENMC_PRESETS   ?= all
OPENMC_MODE      ?= hom
OPENMC_DIR       ?=
BENCH_FLAGS      ?=
BOOTSTRAP_FLAGS  ?=
OPAM_INIT_FLAGS  ?=

# Granular precision / mesh overrides
HEX_SUBDIV       ?=
RZ_NR            ?=
RZ_NZ            ?=
PIN_SHELLS       ?=
BURNUP_STEPS     ?=
TRANSIENT_STEPS  ?=
SCURVE_POINTS    ?=
CRAM_ZONES       ?=
K_TOL            ?=
FLUX_TOL         ?=
TH_TOL           ?=
TOL              ?=
NHOT             ?=
SKIP_VTK         ?=
SECTOR120        ?=
FAST             ?=
FULL_117K        ?=

# Verification & profiling knobs
CRATE             ?= atome-kernel
HARNESS           ?=
CMD               ?=
CASE              ?= eigen
SCALE             ?= --fine
KERNEL            ?= all
ITERS             ?=
MIN_MS            ?= 900
TRACE_TEMPLATE    ?= CPU Counters
TOP               ?= 25
SYM               ?= apply_bwd
GPU_BENCH_LABEL   ?= latest
GPU_BENCH_KERNELS ?= all
GPU_BENCH_ITERS   ?= 20
GPU_BENCH_COMPARE ?=

# ---------------------------------------------------------------------------
# Resolved Paths & Shared CLI Wrappers
# ---------------------------------------------------------------------------
ABS_OUT_DIR         := $(abspath $(OUT_DIR))
ABS_RESULTS_DIR     := $(abspath $(RESULTS_DIR))
ABS_ORACLE_DIR      := $(abspath $(ORACLE_DIR))
ABS_PTX_CACHE_DIR   := $(abspath $(PTX_CACHE_DIR))
ABS_GPU_RESULTS_DIR := $(abspath $(GPU_RESULTS_DIR))
ABS_GPU_BENCH_DIR   := $(abspath $(GPU_BENCH_DIR))
ABS_PERF_OUT_DIR    := $(abspath $(PERF_OUT_DIR))
ABS_BUNDLE          := $(if $(BUNDLE),$(abspath $(BUNDLE)),)
ABS_JEFF_BUNDLE     := $(if $(JEFF_BUNDLE),$(abspath $(JEFF_BUNDLE)),)
ABS_OPENMC_DIR      := $(if $(OPENMC_DIR),$(abspath $(OPENMC_DIR)),)
EFFECTIVE_3D_BUNDLE := $(or $(ABS_BUNDLE),$(DEFAULT_JEFF_BUNDLE))

COMMON_PREC_OVERRIDES := \
	$(if $(filter 1 true yes,$(FAST)),--fast,) \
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
	$(if $(TOL),--tol "$(TOL)",) \
	$(if $(K_TOL),--k-tol "$(K_TOL)",) \
	$(if $(FLUX_TOL),--flux-tol "$(FLUX_TOL)",) \
	$(if $(TH_TOL),--th-tol "$(TH_TOL)",) \
	$(if $(filter 1 true yes,$(SKIP_VTK)),--skip-vtk,) \
	$(if $(filter 1 true yes,$(FULL_117K)),--full-117k,)

PRECISION_ARGS     := --precision "$(PRECISION)" $(COMMON_PREC_OVERRIDES)
GPU_PRECISION_ARGS := --precision "$(GPU_PRECISION)" $(COMMON_PREC_OVERRIDES)
SPX_CLI_FLAGS      := $(PRECISION_ARGS) \
	$(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) \
	$(if $(SPX_PRESET),--preset "$(SPX_PRESET)",) \
	$(if $(filter 1 true yes,$(SECTOR120)),--sector120,)
GPU_KERNELS_FLAGS  := $(GPU_PRECISION_ARGS) \
	$(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) \
	--device "$(GPU_DEVICE)"
FAST_FLAG          := $(if $(filter 1 true yes,$(FAST)),--fast,)

CLI_RUN        := cd "$(SERVICE_B_DIR)" && RUSTFLAGS="-C target-cpu=native $${RUSTFLAGS:-}" cargo run --release -p atome-cli $(CLI_FEATURES) --locked --
CLI_RUN_AWAKE  := cd "$(SERVICE_B_DIR)" && RUSTFLAGS="-C target-cpu=native $${RUSTFLAGS:-}" $(KEEP_AWAKE) cargo run --release -p atome-cli $(CLI_FEATURES) --locked --
CUDA_RUN       := cd "$(SERVICE_B_DIR)" && RUSTFLAGS="-C target-cpu=native $${RUSTFLAGS:-}" ATOME_PTX_CACHE_DIR="$(ABS_PTX_CACHE_DIR)" cargo run --release -p atome-cli --no-default-features --features cuda --locked --
CUDA_RUN_AWAKE := cd "$(SERVICE_B_DIR)" && RUSTFLAGS="-C target-cpu=native $${RUSTFLAGS:-}" ATOME_PTX_CACHE_DIR="$(ABS_PTX_CACHE_DIR)" $(KEEP_AWAKE) cargo run --release -p atome-cli --no-default-features --features cuda --locked --

# Helper for macOS xctrace PMU export (shared by perf-counters & perf-kernel-counters)
define EXPORT_XCTRACE_PMU
	xcrun xctrace export --input "$(1).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="time-profile"]' > "$(1)_tp.xml"
	xcrun xctrace export --input "$(1).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="MetricAggregationForProcess"]' > "$(1)_pmu.xml" 2>/dev/null || : > "$(1)_pmu.xml"
	xcrun xctrace export --input "$(1).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="ProcessCPUUsage"]' > "$(1)_cpu.xml" 2>/dev/null || : > "$(1)_cpu.xml"
	xcrun xctrace export --input "$(1).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="CoreTypeByProcess"]' > "$(1)_core.xml" 2>/dev/null || : > "$(1)_core.xml"
	xcrun xctrace export --input "$(1).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="kdebug-counters-with-time-sample"]' > "$(1)_pmc.xml" 2>/dev/null || : > "$(1)_pmc.xml"
	xcrun xctrace export --input "$(1).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="CountingModeSamples"]' > "$(1)_stalls.xml" 2>/dev/null || : > "$(1)_stalls.xml"
	"$(PROF_BIN)" profile analyze-xctrace "$(1)_tp.xml" \
		--counters "$(1)_pmu.xml" --cpu-usage "$(1)_cpu.xml" --core-type "$(1)_core.xml" \
		--pmc "$(1)_pmc.xml" --stalls "$(1)_stalls.xml" \
		--binary "$(PROF_BIN)" --top "$(TOP)" --lines
endef

.PHONY: help jeff jeff-dry-run cpu nem-bench gpu colab colab-dry-run bench-1968 \
	all service-a-setup service-a service-a-cli build release release-portable release-cuda \
	fmt fmt-check clippy lint \
	test-a test-b test-cross test creusot creusot-prove kani kani-harness verify portable-check cuda-check check ci \
	deplete-3d-bench deplete-3d-bench-gpu transient-3d-bench transient-3d-bench-gpu spx-bench spx-ce-bench spx-ce-bench-gpu accuracy-pass oecd-sfr-bench phenix-crw-bench \
	spx-scorecard m10-scorecard nem-cmfd-bench subchannel-bench bepu-bench bepu-hero pin-cutout-bench uq-ensemble \
	viz-demo eigen-demo deplete-demo th-demo transient-demo kgh-bench demos dump-oracle \
	cuda-probe cuda-test-gpu cuda-verify-oracle gpu-kernels-bench bepu-bench-gpu bepu-hero-gpu pin-cutout-bench-gpu uq-ensemble-gpu \
	report-assets-gpu prune-results pack-gpu-results pack-vps-openmc report-gpu bench-multi-gpu bootstrap bootstrap-dry-run \
	colab-jeff33 colab-jeff33-dry-run \
	docs-lint docs docs-papers docs-bench report-assets report core-map openmc-tier1-decks emit-openmc-core \
	verify-contracts inspect-bundle verify-2g-kinf bepu-replot \
	build-profiling profile profile-fast profile-detail profile-csv \
	profile-viz profile-eigen profile-deplete profile-th \
	profile-kernels profile-kernel perf-hotspots perf-counters perf-kernel-counters perf-asm profile-xctrace \
	profile-gpu gpu-bench gpu-bench-dry-run gpu-nsys gpu-ncu \
	clean-a clean-b clean-export clean clean-opam clean-all

help: ## Show available Atome targets
	@printf "Atome build, verification, and simulation targets:\n"
	@awk 'BEGIN {FS = ":.*## "} /^##@ / {printf "\n%s:\n", substr($$0, 5)} /^[a-zA-Z0-9_.-]+:.*## / {printf "  %-22s %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@printf "\nCommon examples:\n"
	@printf "  make jeff                                             # Build JEFF-3.3 ECCO-33 bundle\n"
	@printf "  make cpu                                              # Run NEM steady + 3D 33G depletion + 100s transient on CPU\n"
	@printf "  make cpu CPU_SUITE=nem                                # Run 33G NEM steady suite only (ECCO-33, Hex1, Tri1)\n"
	@printf "  make cpu NEM_TOL=basic                                # Same at APOLLO3-parity tolerances (default: precision)\n"
	@printf "  make deplete-3d-bench DEP_SOLVER=nem SUBDIVISION=tri1 DEP_STEPS=1 DEP_EFPD=15\n"
	@printf "  make gpu GPU_PRECISION=extreme                        # Run CUDA oracle + kernels + BEPU + pin cutout locally\n"
	@printf "  make colab GPU_SLOT=g4 GPU_PRECISION=extreme          # Run full GPU suite inside Colab\n"

# ---------------------------------------------------------------------------
##@ Main Workflows (Start Here)
# ---------------------------------------------------------------------------
jeff: ## Create the SHA-256-locked JEFF-3.3 ECCO-33 bundle (JEFF_MODE=auto|local|colab)
	@if [ "$(JEFF_MODE)" = "colab" ] || { [ "$(JEFF_MODE)" = "auto" ] && [ -d "/content" ]; }; then \
		$(KEEP_AWAKE) "$(ROOT_DIR)/scripts/colab" cpu --mode jeff $(COLAB_FLAGS); \
	else \
		$(KEEP_AWAKE) "$(ROOT_DIR)/scripts/colab_jeff33_pipeline.sh" $(JEFF33_FLAGS); \
	fi

jeff-dry-run: ## Preview the JEFF-3.3 bundle build without downloading or running external tools
	@if [ "$(JEFF_MODE)" = "colab" ] || { [ "$(JEFF_MODE)" = "auto" ] && [ -d "/content" ]; }; then \
		"$(ROOT_DIR)/scripts/colab" cpu --mode jeff --dry-run $(COLAB_FLAGS); \
	else \
		"$(ROOT_DIR)/scripts/colab_jeff33_pipeline.sh" --dry-run $(JEFF33_FLAGS); \
	fi

cpu: ## Run CPU simulations (CPU_SUITE=all|nem|deplete|transient|demos)
	@case "$(CPU_SUITE)" in \
		all)       rc=0; $(MAKE) nem-bench || rc=$$?; $(MAKE) deplete-3d-bench || rc=$$?; $(MAKE) transient-3d-bench || rc=$$?; exit $$rc ;; \
		nem)       $(MAKE) nem-bench ;; \
		deplete)   $(MAKE) deplete-3d-bench ;; \
		transient) $(MAKE) transient-3d-bench ;; \
		demos)     $(MAKE) demos ;; \
		*) echo "error: unknown CPU_SUITE='$(CPU_SUITE)' (expected all|nem|deplete|transient|demos)" >&2; exit 2 ;; \
	esac

nem-bench: ## Run 33G NEM steady-state CPU benchmarks (NEM_TOL=precision|basic|production|standard, NEM_TRI1=1|0, NEM_DIAG=tri1:18|hex1:6, NEM_PROFILE=0|1|2)
	@if [ -n "$(NEM_DIAG)" ]; then \
		cd "$(SERVICE_B_DIR)" && RUSTFLAGS="-C target-cpu=native $${RUSTFLAGS:-}" \
			ATOME_NEM_DIAG="$(NEM_DIAG)" ATOME_M10_NEM_TOL="$(NEM_TOL)" \
			$(if $(filter-out 0,$(NEM_PROFILE)),ATOME_NEM_PROFILE="$(NEM_PROFILE)",) \
			$(if $(NEM_TL),ATOME_NEM_TL="$(NEM_TL)",) \
			$(KEEP_AWAKE) cargo test --release -p atome-cli $(CLI_FEATURES) --locked m10_nem33g_diag -- --ignored --nocapture; \
	else \
		cd "$(SERVICE_B_DIR)" && RUSTFLAGS="-C target-cpu=native $${RUSTFLAGS:-}" \
			ATOME_M10_NEM_TRI1="$(NEM_TRI1)" ATOME_M10_NEM_TOL="$(NEM_TOL)" \
			$(if $(filter-out 0,$(NEM_PROFILE)),ATOME_NEM_PROFILE="$(NEM_PROFILE)",) \
			$(if $(NEM_TL),ATOME_NEM_TL="$(NEM_TL)",) \
			$(KEEP_AWAKE) cargo test --release -p atome-cli $(CLI_FEATURES) --locked m10_cpu_reference_nem33g_tri1 -- --ignored --nocapture; \
	fi

gpu: ## Run GPU simulations locally on CUDA (GPU_SUITE=all|oracle|kernels|bepu|cutout|ce|hero, GPU_PRECISION=ultra|extreme)
	@case "$(GPU_SUITE)" in \
		all) \
			$(MAKE) gpu GPU_SUITE=oracle && \
			$(MAKE) gpu-kernels-bench && \
			$(MAKE) bepu-bench-gpu && \
			$(MAKE) pin-cutout-bench-gpu ;; \
		oracle) \
			$(MAKE) release-cuda && \
			$(MAKE) core-map CLI_FEATURES="--no-default-features --features cuda" && \
			$(MAKE) cuda-probe && \
			if [ ! -f "$(ABS_ORACLE_DIR)/manifest.json" ]; then $(MAKE) dump-oracle CLI_FEATURES="--no-default-features --features cuda"; fi && \
			$(MAKE) cuda-verify-oracle ;; \
		kernels) $(MAKE) gpu-kernels-bench ;; \
		bepu)    $(MAKE) bepu-bench-gpu ;; \
		cutout)  $(MAKE) pin-cutout-bench-gpu ;; \
		ce)      $(MAKE) spx-ce-bench-gpu ;; \
		hero)    $(MAKE) bepu-hero-gpu ;; \
		*) echo "error: unknown GPU_SUITE='$(GPU_SUITE)' (expected all|oracle|kernels|bepu|cutout|ce|hero)" >&2; exit 2 ;; \
	esac

colab: ## Run GPU suite inside Google Colab (GPU_SLOT=t4|l4|a100|g4|h100|auto, GPU_PRECISION=ultra|extreme, TOL=precision|basic, COLAB_MODE=gpu|full|kernels-only|cutout|jeff)
	"$(ROOT_DIR)/scripts/colab" "$(GPU_SLOT)" --precision "$(GPU_PRECISION)" --mode "$(COLAB_MODE)" \
		$(if $(TOL),--tol "$(TOL)",) \
		$(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) \
		$(if $(ABS_JEFF_BUNDLE),--jeff-bundle "$(ABS_JEFF_BUNDLE)",) \
		$(COLAB_FLAGS)

colab-dry-run: ## Preview the Colab runner without executing
	"$(ROOT_DIR)/scripts/colab" "$(GPU_SLOT)" --precision "$(GPU_PRECISION)" --mode "$(COLAB_MODE)" --dry-run \
		$(if $(TOL),--tol "$(TOL)",) \
		$(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) \
		$(if $(ABS_JEFF_BUNDLE),--jeff-bundle "$(ABS_JEFF_BUNDLE)",) \
		$(COLAB_FLAGS)

bench-1968: ## Run timing benchmark suite on a 1968G->33G JEFF-3.3 bundle (BUNDLE, BACKEND=auto|cpu|gpu, PRECISION, NEM_TOL, OPENMC_DIR, BENCH_FLAGS)
	"$(ROOT_DIR)/scripts/bench_1968.sh" \
		$(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) \
		$(if $(BACKEND),--backend "$(BACKEND)",) \
		$(if $(PRECISION),--precision "$(PRECISION)",) \
		$(if $(NEM_TOL),--nem-tol "$(NEM_TOL)",) \
		$(if $(OPENMC_DIR),--openmc-dir "$(OPENMC_DIR)",) \
		$(BENCH_FLAGS)

# ---------------------------------------------------------------------------
##@ Build, Lint & Format
# ---------------------------------------------------------------------------
all: build docs ## Build Service A, Service B, and Typst PDFs

service-a-setup: ## Create/sync local OxCaml 5.4.0+ox opam switch in service_a/
	@command -v opam >/dev/null 2>&1 || { echo "error: opam not found"; exit 1; }
	@if [ ! -d "$$HOME/.opam" ]; then opam init --bare --yes $(OPAM_INIT_FLAGS); fi
	@if [ ! -d "$$HOME/.opam/repo/ox" ] && ! opam repository list -s --all 2>/dev/null | grep -Fxq "ox"; then \
		opam repository add --dont-select ox git+https://github.com/oxcaml/opam-repository.git; \
	fi
	@if [ ! -d "$(SERVICE_A_DIR)/_opam" ]; then \
		opam switch create "$(SERVICE_A_DIR)" ocaml-variants.5.4.0+ox --no-install --repositories=ox,default --yes; \
	fi
	opam install --switch="$(SERVICE_A_DIR)" --yes --deps-only --with-test "$(SERVICE_A_DIR)"
	opam install --switch="$(SERVICE_A_DIR)" --yes ocamlformat.0.29.0+ox

service-a: ## Build Service A (OxCaml / Dune, release -O3)
	cd "$(SERVICE_A_DIR)" && $(DUNE_A) build --profile release

service-a-cli: ## Run any Service A subcommand (CMD="<subcommand and args>")
	@test -n "$(strip $(CMD))" || { echo 'usage: make service-a-cli CMD="<subcommand and args>"'; exit 2; }
	cd "$(SERVICE_A_DIR)" && $(DUNE_A) exec --profile release atome_service_a -- $(CMD)

build: service-a ## Build Service A and Service B (debug)
	cd "$(SERVICE_B_DIR)" && cargo build --workspace $(CLI_FEATURES)

release: ## Build Service B release CLI (native ISA)
	cd "$(SERVICE_B_DIR)" && RUSTFLAGS="-C target-cpu=native $${RUSTFLAGS:-}" cargo build --release -p atome-cli $(CLI_FEATURES) --locked

release-portable: ## Build portable CPU release CLI (--no-default-features)
	cd "$(SERVICE_B_DIR)" && RUSTFLAGS="-C target-cpu=native $${RUSTFLAGS:-}" cargo build --release -p atome-cli --no-default-features --locked

release-cuda: ## Build CUDA release CLI (--no-default-features --features cuda)
	cd "$(SERVICE_B_DIR)" && RUSTFLAGS="-C target-cpu=native $${RUSTFLAGS:-}" cargo build --release -p atome-cli --no-default-features --features cuda --locked

fmt: ## Format Service A (dune fmt), Service B (cargo fmt), and CUDA kernels (clang-format)
	cd "$(SERVICE_A_DIR)" && $(DUNE_A) fmt
	cd "$(SERVICE_B_DIR)" && cargo fmt --all
	cd "$(SERVICE_B_DIR)/crates/atome-cuda" && cargo fmt
	if command -v clang-format >/dev/null 2>&1; then clang-format -i "$(SERVICE_B_DIR)"/crates/atome-cuda/kernels/*.cu; fi

fmt-check: ## Check formatting and column-style rules across Service A, Service B, and CUDA kernels
	cd "$(SERVICE_A_DIR)" && $(DUNE_A) build @fmt
	cd "$(SERVICE_B_DIR)" && cargo fmt --all -- --check
	cd "$(SERVICE_B_DIR)/crates/atome-cuda" && cargo fmt -- --check
	"$(ROOT_DIR)/scripts/check_rust_style.sh"
	"$(ROOT_DIR)/scripts/check_cuda_style.sh"

clippy: ## Run strict workspace Clippy (--all-targets -D warnings)
	cd "$(SERVICE_B_DIR)" && cargo clippy --workspace --all-targets -- -D warnings

lint: fmt-check clippy ## Run formatting checks and strict Clippy lints

# ---------------------------------------------------------------------------
##@ Test & Formal Verification
# ---------------------------------------------------------------------------
test-a: ## Run Service A unit and QCheck tests (release -O3)
	cd "$(SERVICE_A_DIR)" && $(DUNE_A) runtest --profile release

test-b: ## Run Service B locked workspace tests (reusing Service A release binary if built)
	cd "$(SERVICE_B_DIR)" && $(if $(wildcard $(SERVICE_A_DIR)/_build/default/bin/main.exe),ATOME_SERVICE_A_BIN="$(SERVICE_A_DIR)/_build/default/bin/main.exe",) cargo test --workspace --locked

test-cross: service-a ## Run Service B tests wired to the Service A binary
	cd "$(SERVICE_B_DIR)" && ATOME_SERVICE_A_BIN="$(SERVICE_A_DIR)/_build/default/bin/main.exe" cargo test --workspace --locked

test: test-a test-cross ## Run all Service A and Service B (incl. cross-language) test suites

creusot: ## Replay Creusot formal proofs (atome-kernel)
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo creusot --replay -p atome-kernel

creusot-prove: ## Regenerate and prove Creusot goals (atome-kernel)
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo creusot -p atome-kernel

kani: ## Run Kani bounded model checks (atome-data and atome-kernel)
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo kani -p atome-data -j --output-format terse && $(KEEP_AWAKE) cargo kani -p atome-kernel -j --output-format terse

kani-harness: ## Run one Kani harness (HARNESS=<name> [CRATE=atome-kernel])
	@test -n "$(strip $(HARNESS))" || { echo "usage: make kani-harness HARNESS=<harness_name> [CRATE=atome-kernel]"; exit 2; }
	cd "$(SERVICE_B_DIR)" && $(KEEP_AWAKE) cargo kani -p "$(CRATE)" --harness "$(HARNESS)"

verify: creusot kani ## Run Creusot replay and Kani bounded model checking

m10-scorecard: ## Run automated M10 Pinnacle SQA & benchmark gate scorecard
	"$(ROOT_DIR)/scripts/check_m10_scorecard.sh"

portable-check: ## Verify zero-macOS zero-CUDA portable CPU build & Clippy
	cd "$(SERVICE_B_DIR)" && cargo check -p atome-cli --no-default-features --locked
	cd "$(SERVICE_B_DIR)" && cargo clippy -p atome-cli --no-default-features --all-targets -- -D warnings

cuda-check: ## Verify isolated CUDA feature build, Clippy & unit tests
	cd "$(SERVICE_B_DIR)" && cargo check -p atome-cli --no-default-features --features cuda --locked
	cd "$(SERVICE_B_DIR)" && cargo clippy -p atome-cli --no-default-features --features cuda --all-targets -- -D warnings
	cd "$(SERVICE_B_DIR)" && cargo test -p atome-cli --no-default-features --features cuda cuda_feature_gate --locked
	cd "$(SERVICE_B_DIR)/crates/atome-cuda" && cargo clippy --all-targets --features cuda --locked -- -D warnings
	cd "$(SERVICE_B_DIR)/crates/atome-cuda" && cargo test --features cuda --locked

check: fmt-check clippy test creusot ## Fast pre-push gate (fmt, clippy, tests, Creusot replay)

ci: ## Run full local CI pipeline (scripts/ci.sh)
	"$(ROOT_DIR)/scripts/ci.sh"

# ---------------------------------------------------------------------------
##@ Individual CPU Simulations & Benchmarks
# ---------------------------------------------------------------------------
deplete-3d-bench: core-map ## 3D 33G coupled CE/LI CRAM-16 depletion on CPU (DEP_SOLVER=fvm|nem, NEM_TOL=precision|basic, SUBDIVISION=hex1|tri1, DEP_STEPS, DEP_EFPD, BUNDLE)
	$(CLI_RUN_AWAKE) deplete-3d-bench "$(ABS_OUT_DIR)/deplete_3d_bench" \
		$(if $(EFFECTIVE_3D_BUNDLE),--bundle "$(EFFECTIVE_3D_BUNDLE)",) \
		$(if $(SPX_PRESET),--preset "$(SPX_PRESET)",) \
		$(if $(SUBDIVISION),--subdivision "$(SUBDIVISION)",) \
		$(if $(NZ),--nz "$(NZ)",) \
		$(if $(DEP_STEPS),--steps "$(DEP_STEPS)",) \
		$(if $(DEP_EFPD),--efpd "$(DEP_EFPD)",) \
		$(if $(DEP_NUCLIDES),--nuclides "$(DEP_NUCLIDES)",) \
		$(if $(DEP_SOLVER),--solver "$(DEP_SOLVER)",) \
		$(if $(filter precision basic,$(NEM_TOL)),--tol "$(NEM_TOL)",) \
		$(FAST_FLAG)

deplete-3d-bench-gpu: core-map ## 3D 33G coupled CE/LI CRAM-16 depletion on GPU (DEP_SOLVER=fvm|nem, SUBDIVISION=hex1|tri1, DEP_STEPS, DEP_EFPD, BUNDLE)
	mkdir -p "$(ABS_PTX_CACHE_DIR)"
	$(CUDA_RUN_AWAKE) deplete-3d-bench "$(ABS_OUT_DIR)/deplete_3d_bench_gpu" --backend gpu \
		--ptx-cache "$(ABS_PTX_CACHE_DIR)" \
		$(if $(EFFECTIVE_3D_BUNDLE),--bundle "$(EFFECTIVE_3D_BUNDLE)",) \
		$(if $(SPX_PRESET),--preset "$(SPX_PRESET)",) \
		$(if $(SUBDIVISION),--subdivision "$(SUBDIVISION)",) \
		$(if $(NZ),--nz "$(NZ)",) \
		$(if $(DEP_STEPS),--steps "$(DEP_STEPS)",) \
		$(if $(DEP_EFPD),--efpd "$(DEP_EFPD)",) \
		$(if $(DEP_NUCLIDES),--nuclides "$(DEP_NUCLIDES)",) \
		$(if $(DEP_SOLVER),--solver "$(DEP_SOLVER)",) \
		$(if $(filter precision basic,$(NEM_TOL)),--tol "$(NEM_TOL)",) \
		$(FAST_FLAG)

transient-3d-bench: core-map ## 3D 33G 100s coupled CRW/ULOF PCQM transient on CPU (TRANS_SCENARIO, TRANS_T_END, BUNDLE)
	$(CLI_RUN_AWAKE) transient-3d-bench "$(ABS_OUT_DIR)/transient_3d_bench" \
		$(if $(EFFECTIVE_3D_BUNDLE),--bundle "$(EFFECTIVE_3D_BUNDLE)",) \
		$(if $(SPX_PRESET),--preset "$(SPX_PRESET)",) \
		$(if $(TRANS_SCENARIO),--scenario "$(TRANS_SCENARIO)",) \
		$(if $(TRANS_T_END),--t-end "$(TRANS_T_END)",) \
		$(FAST_FLAG)

transient-3d-bench-gpu: core-map ## 3D 33G 100s coupled CRW/ULOF PCQM transient on GPU (TRANS_SCENARIO, TRANS_T_END, BUNDLE)
	mkdir -p "$(ABS_PTX_CACHE_DIR)"
	$(CUDA_RUN_AWAKE) transient-3d-bench "$(ABS_OUT_DIR)/transient_3d_bench_gpu" --backend gpu \
		--ptx-cache "$(ABS_PTX_CACHE_DIR)" \
		$(if $(EFFECTIVE_3D_BUNDLE),--bundle "$(EFFECTIVE_3D_BUNDLE)",) \
		$(if $(SPX_PRESET),--preset "$(SPX_PRESET)",) \
		$(if $(TRANS_SCENARIO),--scenario "$(TRANS_SCENARIO)",) \
		$(if $(TRANS_T_END),--t-end "$(TRANS_T_END)",) \
		$(FAST_FLAG)

spx-bench: core-map ## 919-hex Superphenix start-up benchmark on CPU
	$(CLI_RUN) spx-bench "$(ABS_OUT_DIR)/spx_bench" $(SPX_CLI_FLAGS)

spx-ce-bench: core-map ## CMP/C1D/Nominal Superphenix vs OpenMC CE scorecard on CPU
	$(CLI_RUN_AWAKE) spx-ce-bench "$(ABS_OUT_DIR)/spx_ce_bench" \
		--presets "$(SPX_PRESETS)" --backend cpu $(PRECISION_ARGS) \
		$(if $(EFFECTIVE_3D_BUNDLE),--bundle "$(EFFECTIVE_3D_BUNDLE)",) \
		$(if $(ABS_OPENMC_DIR),--openmc-dir "$(ABS_OPENMC_DIR)",)

accuracy-pass: core-map ## NEM vs OpenMC CE on hom decks, k error split into data vs solver (OPENMC_DIR, BUNDLE, NEM_TOL, SPX_PRESETS)
	@if [ -z "$(ABS_OPENMC_DIR)" ]; then echo "error: set OPENMC_DIR to the hom deck dir holding <preset>/statepoint.*.h5 (scripts/colab_openmc_ce.sh --mode hom)" >&2; exit 2; fi
	$(CLI_RUN_AWAKE) accuracy-pass "$(ABS_OUT_DIR)/accuracy_pass" \
		--openmc-dir "$(ABS_OPENMC_DIR)" --presets "$(SPX_PRESETS)" \
		$(if $(filter precision basic,$(NEM_TOL)),--tol "$(NEM_TOL)",) \
		$(if $(EFFECTIVE_3D_BUNDLE),--bundle "$(EFFECTIVE_3D_BUNDLE)",)

oecd-sfr-bench: ## OECD/NEA SFR 3-core burnup benchmark
	$(CLI_RUN) oecd-sfr-bench "$(ABS_OUT_DIR)/oecd_sfr_bench" $(PRECISION_ARGS)

phenix-crw-bench: ## Superphenix NRI & Phenix EOL CRW benchmark
	$(CLI_RUN) phenix-crw-bench "$(ABS_OUT_DIR)/phenix_crw_bench" $(PRECISION_ARGS)

spx-scorecard: core-map ## Full SFR benchmark matrix + SHA-256 scorecard
	$(CLI_RUN_AWAKE) spx-scorecard "$(ABS_OUT_DIR)/m7a_scorecard" $(SPX_CLI_FLAGS)

nem-cmfd-bench: core-map ## Trigonal-Z NEM, odCMFD & rod-cusping suite
	$(CLI_RUN_AWAKE) nem-cmfd-bench "$(ABS_OUT_DIR)/m7b_validation" $(PRECISION_ARGS)

subchannel-bench: core-map ## DASSH subchannel mixing & hot-SA zoom
	$(CLI_RUN_AWAKE) subchannel-bench "$(ABS_OUT_DIR)/m8a_bench" $(PRECISION_ARGS)

bepu-bench: ## BEPU UQ showcases on CPU (BEPU_STAGES=scurve,steady,transient)
	$(CLI_RUN_AWAKE) bepu-bench "$(ABS_OUT_DIR)/m8c_bench" --backend cpu --stages "$(BEPU_STAGES)" --lanes "$(BEPU_LANES)" --replicas "$(BEPU_REPLICAS)" $(PRECISION_ARGS) $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",)

bepu-hero: ## Flagship G4 hero BEPU simulation on CPU (G4_REGIME=a|b|both)
	$(CLI_RUN_AWAKE) bepu-hero "$(ABS_OUT_DIR)/m8c_g4_hero" --regime "$(G4_REGIME)" --replicas "$(G4_REPLICAS)" $(if $(G4_LANES),--lanes "$(G4_LANES)",) --backend cpu $(PRECISION_ARGS) $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",)

pin-cutout-bench: core-map ## Tier 3 local explicit pin-mesh cutout benchmark on CPU
	$(CLI_RUN_AWAKE) pin-cutout-bench "$(ABS_OUT_DIR)/m9_bench" --cluster "$(CUTOUT_CLUSTER)" --backend cpu $(PRECISION_ARGS) $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",)

uq-ensemble: ## UQ ensemble on CPU (UQ_MODE=fixed|critical|sweep)
	$(CLI_RUN) uq-ensemble "$(ABS_OUT_DIR)/uq_$(UQ_MODE)" --mode "$(UQ_MODE)" --backend cpu $(PRECISION_ARGS)

viz-demo: ## Fixed-source SP3 HexZ + RZ demo
	$(CLI_RUN) viz-demo "$(ABS_OUT_DIR)/viz_demo" $(PRECISION_ARGS)

eigen-demo: ## 3D Hex-Z eigen + discrete adjoint demo
	$(CLI_RUN) solve-eigen-demo "$(ABS_OUT_DIR)/eigen_demo" $(PRECISION_ARGS)

deplete-demo: ## RZ burnup demo
	$(CLI_RUN) deplete-demo "$(ABS_OUT_DIR)/deplete_demo" $(PRECISION_ARGS)

th-demo: ## Coupled thermal-hydraulics demo
	$(CLI_RUN) th-demo "$(ABS_OUT_DIR)/th_demo" $(PRECISION_ARGS)

transient-demo: ## Transient demo (PCQM vs Direct BDF-2)
	$(CLI_RUN) transient-demo "$(ABS_OUT_DIR)/transient_demo" $(PRECISION_ARGS)

kgh-bench: ## Superphenix KGH stationary feedback benchmark
	$(CLI_RUN) kgh-bench "$(ABS_OUT_DIR)/kgh_bench" $(PRECISION_ARGS)

demos: viz-demo eigen-demo deplete-demo th-demo transient-demo kgh-bench ## Run all CPU demos

dump-oracle: core-map ## Export SHA-256-sealed CPU-oracle golden fixtures into $(ORACLE_DIR)
	mkdir -p "$(ABS_ORACLE_DIR)"
	$(CLI_RUN) dump-oracle "$(ABS_ORACLE_DIR)" $(FAST_FLAG)

# ---------------------------------------------------------------------------
##@ Individual GPU & Colab Targets
# ---------------------------------------------------------------------------
cuda-probe: ## Probe attached NVIDIA GPU, CUDA driver/NVRTC & ECC status
	$(CUDA_RUN) cuda-probe

cuda-test-gpu: ## Run GPU test suite on attached CUDA device via scripts/gpu_bench
	$(KEEP_AWAKE) "$(ROOT_DIR)/scripts/gpu_bench" "$(TEST_GPU_SLOT)" --mode tests

cuda-verify-oracle: ## Verify GPU SP3/CRAM-16/Tier-2b kernels against CPU oracle in $(ORACLE_DIR)
	mkdir -p "$(ABS_PTX_CACHE_DIR)"
	$(CUDA_RUN) cuda-verify-oracle "$(ABS_ORACLE_DIR)" --ptx-cache "$(ABS_PTX_CACHE_DIR)" $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) --out "$(ABS_OUT_DIR)/cuda_oracle"

gpu-kernels-bench: ## GPU SP3 CMFD + batched CRAM-16 + Tier 2b TH
	mkdir -p "$(ABS_PTX_CACHE_DIR)"
	$(CUDA_RUN) gpu-kernels-bench "$(ABS_OUT_DIR)/m8b_bench" --oracle-dir "$(ABS_ORACLE_DIR)" --ptx-cache "$(ABS_PTX_CACHE_DIR)" $(GPU_KERNELS_FLAGS)

bepu-bench-gpu: ## BEPU showcases on CUDA
	mkdir -p "$(ABS_PTX_CACHE_DIR)"
	$(CUDA_RUN_AWAKE) bepu-bench "$(ABS_OUT_DIR)/m8c_bench_gpu" --backend gpu --stages "$(BEPU_STAGES)" --lanes "$(BEPU_LANES)" --replicas "$(BEPU_REPLICAS)" $(GPU_PRECISION_ARGS) $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",)

bepu-hero-gpu: ## Flagship G4 hero BEPU simulation on CUDA (--strict-g4)
	mkdir -p "$(ABS_PTX_CACHE_DIR)"
	$(CUDA_RUN_AWAKE) bepu-hero "$(ABS_OUT_DIR)/m8c_g4_hero_gpu" --regime "$(G4_REGIME)" --replicas "$(G4_REPLICAS)" $(if $(G4_LANES),--lanes "$(G4_LANES)",) --backend gpu --device "$(GPU_DEVICE)" --ptx-cache "$(ABS_PTX_CACHE_DIR)" --strict-g4 $(GPU_PRECISION_ARGS) $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",)

pin-cutout-bench-gpu: ## Tier 3 local explicit pin-mesh cutout benchmark on CUDA
	@if [ ! -f "$(ROOT_DIR)/data/core_maps/superphenix_919.json" ] || [ ! -f "$(ROOT_DIR)/data/core_maps/superphenix_919_nominal.json" ] || [ ! -f "$(ROOT_DIR)/data/core_maps/superphenix_919_c1d.json" ]; then \
		mkdir -p "$(ROOT_DIR)/data/core_maps"; \
		$(CUDA_RUN) emit-core-map "$(ROOT_DIR)/data/core_maps/superphenix_919.json" --preset cmp; \
		$(CUDA_RUN) emit-core-map "$(ROOT_DIR)/data/core_maps/superphenix_919_nominal.json" --preset nominal; \
		$(CUDA_RUN) emit-core-map "$(ROOT_DIR)/data/core_maps/superphenix_919_c1d.json" --preset c1d; \
	fi
	mkdir -p "$(ABS_PTX_CACHE_DIR)"
	$(CUDA_RUN_AWAKE) pin-cutout-bench "$(ABS_OUT_DIR)/m9_bench" --cluster "$(CUTOUT_CLUSTER)" --backend gpu --device "$(GPU_DEVICE)" $(GPU_PRECISION_ARGS) $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",)

spx-ce-bench-gpu: ## CMP/C1D/Nominal Superphenix vs OpenMC CE scorecard on CUDA
	@if [ ! -f "$(ROOT_DIR)/data/core_maps/superphenix_919.json" ] || [ ! -f "$(ROOT_DIR)/data/core_maps/superphenix_919_nominal.json" ] || [ ! -f "$(ROOT_DIR)/data/core_maps/superphenix_919_c1d.json" ]; then \
		mkdir -p "$(ROOT_DIR)/data/core_maps"; \
		$(CUDA_RUN) emit-core-map "$(ROOT_DIR)/data/core_maps/superphenix_919.json" --preset cmp; \
		$(CUDA_RUN) emit-core-map "$(ROOT_DIR)/data/core_maps/superphenix_919_nominal.json" --preset nominal; \
		$(CUDA_RUN) emit-core-map "$(ROOT_DIR)/data/core_maps/superphenix_919_c1d.json" --preset c1d; \
	fi
	mkdir -p "$(ABS_PTX_CACHE_DIR)"
	$(CUDA_RUN_AWAKE) spx-ce-bench "$(ABS_OUT_DIR)/spx_ce_bench" \
		--presets "$(SPX_PRESETS)" --backend gpu --device "$(GPU_DEVICE)" --ptx-cache "$(ABS_PTX_CACHE_DIR)" $(GPU_PRECISION_ARGS) \
		$(if $(EFFECTIVE_3D_BUNDLE),--bundle "$(EFFECTIVE_3D_BUNDLE)",) \
		$(if $(ABS_OPENMC_DIR),--openmc-dir "$(ABS_OPENMC_DIR)",)

uq-ensemble-gpu: ## UQ ensemble on CUDA (UQ_BACKEND=gpu|gpu-batched, UQ_LANES<=64)
	mkdir -p "$(ABS_PTX_CACHE_DIR)"
	$(CUDA_RUN_AWAKE) uq-ensemble "$(ABS_OUT_DIR)/uq_$(UQ_MODE)_$(UQ_BACKEND)" --mode "$(UQ_MODE)" --backend "$(UQ_BACKEND)" --lanes "$(UQ_LANES)" $(GPU_PRECISION_ARGS)

report-assets-gpu: ## Run phased GPU suite into $(GPU_RESULTS_DIR)/$(GPU_SLOT)
	mkdir -p "$(ABS_PTX_CACHE_DIR)" "$(ABS_GPU_RESULTS_DIR)/$(GPU_SLOT)"
	$(CUDA_RUN_AWAKE) report-assets-gpu "$(ABS_GPU_RESULTS_DIR)/$(GPU_SLOT)" \
		$(if $(ORACLE_DIR),--oracle-dir "$(ABS_ORACLE_DIR)",) \
		--ptx-cache "$(ABS_PTX_CACHE_DIR)" --device "$(GPU_DEVICE)" \
		$(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) \
		$(GPU_PRECISION_ARGS) \
		$(if $(filter-out all,$(GPU_PHASE)),--phase "$(GPU_PHASE)",) \
		$(if $(M8C_REPORT_STAGES),--m8c-stages "$(M8C_REPORT_STAGES)",) \
		$(if $(M8C_REPORT_REPLICAS),--m8c-replicas "$(M8C_REPORT_REPLICAS)",)

prune-results: ## Prune VTUs, duplicate GPU SVGs, and unreferenced raw CSVs from docs/results*
	"$(ROOT_DIR)/scripts/prune_results.sh"

pack-gpu-results: ## Archive $(GPU_RESULTS_DIR)/$(GPU_SLOT) into export/atome_gpu_$(GPU_SLOT).tar.gz
	mkdir -p "$(EXPORT_DIR)"
	"$(ROOT_DIR)/scripts/prune_results.sh" --gpu-slot "$(ABS_GPU_RESULTS_DIR)/$(GPU_SLOT)"
	COPYFILE_DISABLE=1 tar -czf "$(EXPORT_DIR)/atome_gpu_$(GPU_SLOT).tar.gz" -C "$(ABS_GPU_RESULTS_DIR)" "$(GPU_SLOT)"
	@printf "Packed %s -> export/atome_gpu_%s.tar.gz\nLocal unpack: tar -xzf atome_gpu_%s.tar.gz -C docs/results_gpu && make docs-bench\n" "$(GPU_RESULTS_DIR)/$(GPU_SLOT)" "$(GPU_SLOT)" "$(GPU_SLOT)"

report-gpu: report-assets-gpu docs-bench ## Run GPU suite and compile main_results.pdf & main_benchmarks.pdf

bench-multi-gpu: ## Multi-GPU apples-to-apples benchmark (GPU_SLOT=l4|a100|g4|h100|auto)
	"$(ROOT_DIR)/scripts/bench_multi_gpu" "$(GPU_SLOT)" --precision "$(GPU_PRECISION)" $(BENCH_FLAGS)

bootstrap: ## Bootstrap Linux x86_64 CUDA host (optional BOOTSTRAP_FLAGS=...)
	"$(ROOT_DIR)/scripts/blackwell_bootstrap.sh" $(BOOTSTRAP_FLAGS)

bootstrap-dry-run: ## Preview Linux x86_64 CUDA bootstrap script
	"$(ROOT_DIR)/scripts/blackwell_bootstrap.sh" --dry-run $(BOOTSTRAP_FLAGS)

# Compatibility aliases for scripts and docs referencing colab-jeff33*
colab-jeff33: ## Alias for local JEFF-3.3 pipeline (see `make jeff`)
	$(KEEP_AWAKE) "$(ROOT_DIR)/scripts/colab_jeff33_pipeline.sh" $(JEFF33_FLAGS)

colab-jeff33-dry-run: ## Preview JEFF-3.3 pipeline (see `make jeff-dry-run`)
	"$(ROOT_DIR)/scripts/colab_jeff33_pipeline.sh" --dry-run $(JEFF33_FLAGS)

# ---------------------------------------------------------------------------
##@ Docs, Core Maps & Bundle Tools
# ---------------------------------------------------------------------------
docs-lint: ## Check Typst docs for raw `#ident` leaks and subscript-call traps
	@perl -ne 'my $$l=$$.; while (/(`[^`\n]*`)/g) { if ($$1 =~ /#[a-zA-Z]/) { print STDERR "$$ARGV:$$l: raw Typst leak in backticks: $$1\n"; $$err=1; } } if (/_"[^"]+"\(/ ) { print STDERR "$$ARGV:$$l: Typst subscript-function-call trap (add space before parenthesis): $$&\n"; $$err=1; } close ARGV if eof; END { exit($$err ? 1 : 0); }' $(DOCS_DIR)/main_*.typ $(DOCS_DIR)/common/*.typ $(DOCS_DIR)/sections_physics/*.typ $(DOCS_DIR)/sections_numerics/*.typ $(DOCS_DIR)/paper/*.typ

docs: docs-lint ## Compile all 5 Typst monograph PDFs to export/
	mkdir -p "$(EXPORT_DIR)"
	for f in main_physics main_numerics main_results main_benchmarks main_guide; do \
		typst compile "$(DOCS_DIR)/$$f.typ" "$(EXPORT_DIR)/$$f.pdf"; \
	done

docs-papers: docs-lint ## Compile all 3 research paper PDFs from docs/paper/ to export/
	mkdir -p "$(EXPORT_DIR)"
	for f in atome_paper atome_verification_paper atome_mc_paper; do \
		typst compile --root "$(DOCS_DIR)" "$(DOCS_DIR)/paper/$$f.typ" "$(EXPORT_DIR)/$$f.pdf"; \
	done

docs-bench: docs-lint ## Compile export/main_results.pdf & export/main_benchmarks.pdf
	mkdir -p "$(EXPORT_DIR)"
	typst compile "$(DOCS_DIR)/main_results.typ" "$(EXPORT_DIR)/main_results.pdf"
	typst compile "$(DOCS_DIR)/main_benchmarks.typ" "$(EXPORT_DIR)/main_benchmarks.pdf"

report-assets: ## Regenerate $(RESULTS_DIR) SVG/CSV assets for ATOME-REPORT-01
	rm -rf "$(EXPORT_DIR)/.report_assets_staging"
	mkdir -p "$(EXPORT_DIR)/.report_assets_staging" "$(ABS_RESULTS_DIR)"
	$(CLI_RUN_AWAKE) report-assets "$(EXPORT_DIR)/.report_assets_staging" $(PRECISION_ARGS)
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

report: docs-lint report-assets ## Regenerate report assets and compile main_results.pdf & main_guide.pdf
	mkdir -p "$(EXPORT_DIR)"
	typst compile "$(DOCS_DIR)/main_results.typ" "$(EXPORT_DIR)/main_results.pdf"
	typst compile "$(DOCS_DIR)/main_guide.typ" "$(EXPORT_DIR)/main_guide.pdf"

core-map: ## Export canonical 919-SA Superphenix CMP, nominal & C1D JSON core maps
	mkdir -p "$(ROOT_DIR)/data/core_maps"
	$(CLI_RUN) emit-core-map "$(ROOT_DIR)/data/core_maps/superphenix_919.json" --preset cmp
	$(CLI_RUN) emit-core-map "$(ROOT_DIR)/data/core_maps/superphenix_919_nominal.json" --preset nominal
	$(CLI_RUN) emit-core-map "$(ROOT_DIR)/data/core_maps/superphenix_919_c1d.json" --preset c1d

openmc-tier1-decks: ## Emit headless OpenMC Tier 1 XML decks
	mkdir -p "$(ABS_OUT_DIR)/openmc_tier1_decks"
	cd "$(SERVICE_A_DIR)" && $(DUNE_A) exec --profile release atome_service_a -- emit-openmc-tier1-decks "$(ABS_OUT_DIR)/openmc_tier1_decks"

pack-vps-openmc: ## Bundle portable repo-free VPS OpenMC CE pack (9 decks + bench + runner)
	"$(ROOT_DIR)/scripts/pack_vps_openmc.sh" $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",)

emit-openmc-core: core-map ## Emit full-core 919-SA OpenMC CE XML decks (OPENMC_PRESETS=all, OPENMC_MODE=hom|het)
	mkdir -p "$(ABS_OUT_DIR)/openmc_core"
	$(CLI_RUN) emit-openmc-core "$(ABS_OUT_DIR)/openmc_core" --preset "$(OPENMC_PRESETS)" --mode "$(OPENMC_MODE)" $(if $(EFFECTIVE_3D_BUNDLE),--bundle "$(EFFECTIVE_3D_BUNDLE)",)

verify-contracts: ## Verify formal contracts + bundle/Doppler checks
	$(CLI_RUN) verify-contracts "$(ABS_OUT_DIR)/m0_m1" $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",)

inspect-bundle: ## Inspect & SHA-256 verify a NuclearDataBundle (BUNDLE=<dir>)
	@test -n "$(strip $(ABS_BUNDLE))" || { echo "usage: make inspect-bundle BUNDLE=<bundle_dir>"; exit 2; }
	$(CLI_RUN) inspect-bundle "$(ABS_BUNDLE)"

verify-2g-kinf: ## Verify analytic 2-group k_inf on a NuclearDataBundle (BUNDLE=<dir>)
	@test -n "$(strip $(ABS_BUNDLE))" || { echo "usage: make verify-2g-kinf BUNDLE=<bundle_dir>"; exit 2; }
	$(CLI_RUN) verify-2g-kinf "$(ABS_BUNDLE)"

bepu-replot: ## Redraw BEPU figures under $(GPU_RESULTS_DIR) from their CSVs
	$(CLI_RUN) bepu-replot $(wildcard $(ABS_GPU_RESULTS_DIR)/*/m8c_bench $(ABS_GPU_RESULTS_DIR)/*/*/m8c_bench)

# ---------------------------------------------------------------------------
##@ Profiling
# ---------------------------------------------------------------------------
build-profiling: ## Build opt-level=3 + DWARF + frame-pointers profiling binary
	cd "$(SERVICE_B_DIR)" && RUSTFLAGS="-C target-cpu=native -C force-frame-pointers=yes $${RUSTFLAGS:-}" cargo build --profile profiling -p atome-cli $(CLI_FEATURES) --locked

profile: build-profiling ## Run stage profiler across all fine demo cases
	"$(PROF_BIN)" profile all --fine

profile-fast: build-profiling ## Run fast smoke stage profile across all demo cases
	"$(PROF_BIN)" profile all --fast

profile-detail: build-profiling ## Run stage + branch breakdown (CASE=all|viz|eigen|deplete|th SCALE=--fine|--fast)
	"$(PROF_BIN)" profile "$(CASE)" $(SCALE) --detail

profile-csv: build-profiling ## Export stage breakdown CSV to $(PERF_OUT_DIR)/stages_$(CASE).csv
	mkdir -p "$(ABS_PERF_OUT_DIR)"
	"$(PROF_BIN)" profile "$(CASE)" $(SCALE) --detail --csv "$(ABS_PERF_OUT_DIR)/stages_$(CASE).csv"

profile-viz profile-eigen profile-deplete profile-th: build-profiling ## Profile one demo stage in detail
	"$(PROF_BIN)" profile "$(patsubst profile-%,%,$@)" --fine --detail

profile-kernels: build-profiling ## Run all isolated CPU micro-kernel benchmarks
	"$(PROF_BIN)" profile kernel all $(SCALE)

profile-kernel: build-profiling ## Benchmark one micro-kernel (KERNEL=spmv|ic0|pcg|tdma|bondarenko|cram)
	"$(PROF_BIN)" profile kernel "$(KERNEL)" $(SCALE) $(if $(ITERS),--iters $(ITERS),)

perf-hotspots: build-profiling ## OS callstack hotspot + line profiler (macOS xctrace or Linux perf)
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

perf-counters: build-profiling ## Hardware PMU counters, IPC & stalls (macOS xctrace or Linux perf stat)
	mkdir -p "$(ABS_PERF_OUT_DIR)"
ifeq ($(UNAME_S),Darwin)
	rm -rf "$(ABS_PERF_OUT_DIR)/counters_$(CASE).trace"
	xcrun xctrace record --template '$(TRACE_TEMPLATE)' --no-prompt --output "$(ABS_PERF_OUT_DIR)/counters_$(CASE).trace" --launch -- "$(PROF_BIN)" profile "$(CASE)" $(SCALE) >/dev/null
	$(call EXPORT_XCTRACE_PMU,$(ABS_PERF_OUT_DIR)/counters_$(CASE))
else
	perf stat -e cycles,instructions,cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses,branch-instructions,branch-misses -- "$(PROF_BIN)" profile "$(CASE)" $(SCALE)
endif

perf-kernel-counters: build-profiling ## Micro-kernel hardware counters (KERNEL=..., MIN_MS=900)
	mkdir -p "$(ABS_PERF_OUT_DIR)"
ifeq ($(UNAME_S),Darwin)
	rm -rf "$(ABS_PERF_OUT_DIR)/kcnt_$(KERNEL).trace"
	xcrun xctrace record --template '$(TRACE_TEMPLATE)' --no-prompt --output "$(ABS_PERF_OUT_DIR)/kcnt_$(KERNEL).trace" --launch -- "$(PROF_BIN)" profile kernel "$(KERNEL)" $(SCALE) $(if $(ITERS),--iters $(ITERS),--min-ms $(MIN_MS))
	$(call EXPORT_XCTRACE_PMU,$(ABS_PERF_OUT_DIR)/kcnt_$(KERNEL))
else
	perf stat -e cycles,instructions,cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses,branch-instructions,branch-misses -- "$(PROF_BIN)" profile kernel "$(KERNEL)" $(SCALE) $(if $(ITERS),--iters $(ITERS),--min-ms $(MIN_MS))
endif

perf-asm: build-profiling ## Disassemble hot symbol SYM=... with source lines
	@SYSROOT="$$(rustc --print sysroot)"; HOST="$$(rustc -vV | awk '/^host:/{print $$2}')"; \
	LLVM_BIN="$$SYSROOT/lib/rustlib/$$HOST/bin"; \
	if [ -x "$$LLVM_BIN/llvm-nm" ] && [ -x "$$LLVM_BIN/llvm-objdump" ]; then \
		RANGES="$$( "$$LLVM_BIN/llvm-nm" --defined-only --numeric-sort "$(PROF_BIN)" | c++filt | awk -v pat="$(SYM)" 'NF>=3 {a[NR]=$$1; n[NR]=substr($$0, index($$0,$$3))} END {c=0; for(i=1;i<=NR;i++) if(n[i] ~ pat && a[i] ~ /^[0-9a-fA-F]+$$/){stop=""; for(j=i+1;j<=NR;j++) if(a[j] ~ /^[0-9a-fA-F]+$$/ && a[j]!=a[i]){stop=a[j]; break}; if(stop=="") continue; print "0x"a[i], "0x"stop; c++; if(c>=2) break}}' )"; \
		if [ -z "$$RANGES" ]; then echo "No symbol matching '$(SYM)' found in $(PROF_BIN)"; exit 1; fi; \
		echo "$$RANGES" | while read -r START STOP; do \
			"$$LLVM_BIN/llvm-objdump" -d --start-address="$$START" --stop-address="$$STOP" --demangle --source --line-numbers "$(PROF_BIN)" | sed -n '1,100p'; \
		done; \
	else \
		objdump -d -C "$(PROF_BIN)" | sed '120q'; \
	fi

profile-xctrace: build-profiling ## Save GUI Instruments Time Profiler trace into $(PERF_OUT_DIR)/
	mkdir -p "$(ABS_PERF_OUT_DIR)"
	rm -rf "$(ABS_PERF_OUT_DIR)/profile_$(CASE).trace"
	xcrun xctrace record --template 'Time Profiler' --no-prompt --output "$(ABS_PERF_OUT_DIR)/profile_$(CASE).trace" --launch -- "$(PROF_BIN)" profile "$(CASE)" $(SCALE)

profile-gpu: ## GPU micro-benchmarks & 33G CMFD stage breakdown (--features cuda)
	mkdir -p "$(ABS_PTX_CACHE_DIR)" "$(ABS_GPU_BENCH_DIR)/$(GPU_SLOT)/$(GPU_BENCH_LABEL)"
	$(CUDA_RUN) profile-gpu "$(ABS_GPU_BENCH_DIR)/$(GPU_SLOT)/$(GPU_BENCH_LABEL)" --kernels "$(GPU_BENCH_KERNELS)" --iters "$(GPU_BENCH_ITERS)" --device "$(GPU_DEVICE)" --ptx-cache "$(ABS_PTX_CACHE_DIR)" $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) $(if $(GPU_BENCH_COMPARE),--compare "$(abspath $(GPU_BENCH_COMPARE))",)

gpu-bench: ## Run scripts/gpu_bench micro-kernel harness
	"$(ROOT_DIR)/scripts/gpu_bench" "$(GPU_SLOT)" --mode micro --label "$(GPU_BENCH_LABEL)" --kernels "$(GPU_BENCH_KERNELS)" --iters "$(GPU_BENCH_ITERS)" --device "$(GPU_DEVICE)" $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) $(if $(GPU_BENCH_COMPARE),--compare "$(GPU_BENCH_COMPARE)",)

gpu-bench-dry-run: ## Preview scripts/gpu_bench command sequence
	"$(ROOT_DIR)/scripts/gpu_bench" "$(GPU_SLOT)" --mode micro --label "$(GPU_BENCH_LABEL)" --kernels "$(GPU_BENCH_KERNELS)" --iters "$(GPU_BENCH_ITERS)" --device "$(GPU_DEVICE)" $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",) $(if $(GPU_BENCH_COMPARE),--compare "$(GPU_BENCH_COMPARE)",) --dry-run

gpu-nsys: ## Profile GPU micro-benchmarks under Nsight Systems (nsys)
	"$(ROOT_DIR)/scripts/gpu_bench" "$(GPU_SLOT)" --mode timeline --label "$(GPU_BENCH_LABEL)" --kernels "$(GPU_BENCH_KERNELS)" --iters "$(GPU_BENCH_ITERS)" --device "$(GPU_DEVICE)" $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",)

gpu-ncu: ## Collect Nsight Compute (ncu) hardware counters (GPU_BENCH_KERNELS=spmv)
	"$(ROOT_DIR)/scripts/gpu_bench" "$(GPU_SLOT)" --mode counters --label "$(GPU_BENCH_LABEL)" --kernels "$(GPU_BENCH_KERNELS)" --device "$(GPU_DEVICE)" $(if $(ABS_BUNDLE),--bundle "$(ABS_BUNDLE)",)

# ---------------------------------------------------------------------------
##@ Cleanup
# ---------------------------------------------------------------------------
clean-a: ## Clean Service A build artifacts (_build) without touching _opam
	@if cd "$(SERVICE_A_DIR)" && $(DUNE_A) --version >/dev/null 2>&1; then \
		$(DUNE_A) clean || true; \
	fi
	rm -rf "$(SERVICE_A_DIR)/_build" "$(SERVICE_A_DIR)/test/_build"

clean-b: ## Clean Service B build artifacts (target/)
	@if command -v cargo >/dev/null 2>&1; then \
		cd "$(SERVICE_B_DIR)" && cargo clean; \
		if [ -d "$(SERVICE_B_DIR)/crates/atome-cuda/target" ]; then \
			cd "$(SERVICE_B_DIR)/crates/atome-cuda" && cargo clean; \
		fi; \
	else \
		rm -rf "$(SERVICE_B_DIR)/target" "$(SERVICE_B_DIR)/crates/atome-cuda/target"; \
	fi

clean-export: ## Clean contents inside export/ (plus OUT_DIR and PERF_OUT_DIR)
	@for d in "$(abspath $(EXPORT_DIR))" "$(ABS_OUT_DIR)" "$(ABS_PERF_OUT_DIR)"; do \
		case "$$d" in \
			""|"/"|"$(HOME)"|"$(ROOT_DIR)") \
				echo "error: refusing to remove unsafe directory '$$d'" >&2; \
				exit 2 ;; \
		esac; \
	done
	@if [ -d "$(EXPORT_DIR)" ]; then find "$(EXPORT_DIR)" -mindepth 1 -maxdepth 1 -exec rm -rf {} +; fi
	rm -rf "$(ABS_OUT_DIR)" "$(ABS_PERF_OUT_DIR)"

clean: clean-a clean-b clean-export ## Clean dune, cargo, and contents inside export/

clean-opam: ## Non-destructive opam cache clean on the local Service A switch
	@if command -v opam >/dev/null 2>&1 && opam switch list -s 2>/dev/null | grep -Fxq "$(SERVICE_A_DIR)"; then \
		opam clean --switch="$(SERVICE_A_DIR)" --switch-cleanup --logs --download-cache; \
	elif command -v opam >/dev/null 2>&1; then \
		opam clean --logs --download-cache; \
	fi

clean-all: clean clean-opam ## Clean dune, cargo, export/ contents, and opam caches
