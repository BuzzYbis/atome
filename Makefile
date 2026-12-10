# Atome root Makefile (Zero Python)
SHELL := /bin/zsh
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

ROOT_DIR := $(CURDIR)
SERVICE_A_DIR := $(ROOT_DIR)/service_a
SERVICE_B_DIR := $(ROOT_DIR)/service_b
DOCS_DIR := $(ROOT_DIR)/docs
EXPORT_DIR := $(ROOT_DIR)/export
RESULTS_DIR := $(DOCS_DIR)/results
OUT_DIR ?= $(EXPORT_DIR)/demos
PERF_OUT_DIR ?= $(EXPORT_DIR)/profile
CASE ?= eigen
SCALE ?= --fine
KERNEL ?= all
ITERS ?=
MIN_MS ?= 900
TRACE_TEMPLATE ?= CPU Counters
TOP ?= 25
SYM ?= apply_bwd
UNAME_S := $(shell uname -s)
PROF_BIN := $(SERVICE_B_DIR)/target/profiling/atome-cli

ifneq ($(and $(wildcard $(SERVICE_A_DIR)/_opam),$(shell command -v opam 2>/dev/null)),)
  DUNE_A := opam exec --switch="$(SERVICE_A_DIR)" -- dune
else ifneq ($(shell command -v opam >/dev/null 2>&1 && opam var prefix >/dev/null 2>&1 && echo ok),)
  DUNE_A := opam exec -- dune
else
  DUNE_A := dune
endif

.PHONY: help all service-a build release \
	fmt fmt-check clippy lint \
	test-a test-b test creusot creusot-prove kani verify \
	docs viz-demo eigen-demo deplete-demo th-demo transient-demo kgh-bench demos \
	core-map openmc-tier1-decks spx-bench oecd-sfr-bench phenix-crw-bench m7a-scorecard m7b-bench \
	report-assets report \
	build-profiling profile profile-fast profile-detail profile-csv \
	profile-viz profile-eigen profile-deplete profile-th \
	profile-kernels profile-kernel perf-hotspots perf-counters perf-kernel-counters perf-asm profile-xctrace \
	check ci clean clean-opam clean-all

help: ## Show available Atome targets
	@printf "Atome build, verification, and simulation targets:\n"
	@awk 'BEGIN {FS = ":.*## "} /^##@ / {printf "\n%s:\n", substr($$0, 5)} /^[a-zA-Z0-9_.-]+:.*## / {printf "  %-16s %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@printf "\nVariables:\n  OUT_DIR=%s\n" "$(OUT_DIR)"

##@ Build
all: build docs ## Build Service A, Service B, and Typst PDFs

service-a: ## Build Service A (OxCaml / Dune)
	cd "$(SERVICE_A_DIR)" && $(DUNE_A) build

build: service-a ## Build Service A and Service B (debug)
	cd "$(SERVICE_B_DIR)" && cargo build --workspace

release: ## Build Service B release CLI (atome-cli)
	cd "$(SERVICE_B_DIR)" && cargo build --release -p atome-cli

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

test: test-a test-b ## Run all Service A and Service B test suites

creusot: ## Replay Creusot formal proofs (atome-kernel)
	cd "$(SERVICE_B_DIR)" && cargo creusot --replay -p atome-kernel

creusot-prove: ## Regenerate and prove Creusot goals (atome-kernel)
	cd "$(SERVICE_B_DIR)" && cargo creusot -p atome-kernel

kani: ## Run Kani bounded model checks (atome-data and atome-kernel)
	cd "$(SERVICE_B_DIR)" && cargo kani -p atome-data -j --output-format terse && cargo kani -p atome-kernel -j --output-format terse

verify: creusot kani ## Run Creusot replay and Kani bounded model checking

##@ Docs, Demos & Report
docs: ## Compile ATOME-SPEC-01/02, ATOME-REPORT-01, and ATOME-GUIDE-01 PDFs to export/
	mkdir -p "$(EXPORT_DIR)"
	typst compile "$(DOCS_DIR)/main_physics.typ" "$(EXPORT_DIR)/main_physics.pdf"
	typst compile "$(DOCS_DIR)/main_numerics.typ" "$(EXPORT_DIR)/main_numerics.pdf"
	typst compile "$(DOCS_DIR)/main_results.typ" "$(EXPORT_DIR)/main_results.pdf"
	typst compile "$(DOCS_DIR)/main_guide.typ" "$(EXPORT_DIR)/main_guide.pdf"

viz-demo: ## Run M2 viz-demo into $(OUT_DIR)/viz_demo
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli -- viz-demo "$(OUT_DIR)/viz_demo"

eigen-demo: ## Run M3 solve-eigen-demo into $(OUT_DIR)/eigen_demo
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli -- solve-eigen-demo "$(OUT_DIR)/eigen_demo"

deplete-demo: ## Run M4 deplete-demo into $(OUT_DIR)/deplete_demo
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli -- deplete-demo "$(OUT_DIR)/deplete_demo"

th-demo: ## Run M5 th-demo into $(OUT_DIR)/th_demo
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli -- th-demo "$(OUT_DIR)/th_demo"

transient-demo: ## Run M6 transient-demo (null + $1.15 PCQM vs Direct BDF-2) into $(OUT_DIR)/transient_demo
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli -- transient-demo "$(OUT_DIR)/transient_demo"

kgh-bench: ## Run M6 Superphenix KGH stationary feedback benchmark into $(OUT_DIR)/kgh_bench
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli -- kgh-bench "$(OUT_DIR)/kgh_bench"

demos: viz-demo eigen-demo deplete-demo th-demo transient-demo kgh-bench ## Run all M2-M6 CLI demos into $(OUT_DIR)

##@ Milestone 7a Full-Core SFR Validation
core-map: ## Export canonical 919-SA Superphenix JSON core map to data/core_maps/superphenix_919.json
	mkdir -p "$(ROOT_DIR)/data/core_maps"
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli -- emit-core-map "$(ROOT_DIR)/data/core_maps/superphenix_919.json"

openmc-tier1-decks: ## Emit headless OpenMC Tier 1 XML decks (271/91/31-pin + Fig 6.20 + Fig 6.27C)
	mkdir -p "$(OUT_DIR)/openmc_tier1_decks"
	cd "$(SERVICE_A_DIR)" && $(DUNE_A) exec atome_service_a -- emit-openmc-tier1-decks "$(OUT_DIR)/openmc_tier1_decks"

spx-bench: core-map ## Run M7a 919-hex Superphenix Start-Up Part I benchmark into $(OUT_DIR)/spx_bench
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli -- spx-bench "$(OUT_DIR)/spx_bench" $(if $(BUNDLE),--bundle "$(BUNDLE)",)

oecd-sfr-bench: ## Run M7a OECD/NEA SFR 3-core burnup benchmark into $(OUT_DIR)/oecd_sfr_bench
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli -- oecd-sfr-bench "$(OUT_DIR)/oecd_sfr_bench"

phenix-crw-bench: ## Run M7a Superphenix NRI & Phenix EOL CRW (ACLP on/off) benchmark into $(OUT_DIR)/phenix_crw_bench
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli -- phenix-crw-bench "$(OUT_DIR)/phenix_crw_bench"

m7a-scorecard: core-map ## Run full M7a benchmark matrix and write SHA-256 scorecard to $(OUT_DIR)/m7a_scorecard
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli -- m7a-scorecard "$(OUT_DIR)/m7a_scorecard" $(if $(BUNDLE),--bundle "$(BUNDLE)",)

m7b-bench: core-map ## Run M7b Trigonal-Z NEM, 1G/2G odCMFD, 919-SA re-validation & rod-cusping suite into $(OUT_DIR)/m7b_validation
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli -- m7b-bench "$(OUT_DIR)/m7b_validation"

report-assets: ## Regenerate docs/results SVG/CSV assets for ATOME-REPORT-01
	cd "$(SERVICE_B_DIR)" && cargo run --release -p atome-cli -- report-assets "$(RESULTS_DIR)"

report: report-assets ## Regenerate report assets and compile export/main_results.pdf & main_guide.pdf
	mkdir -p "$(EXPORT_DIR)"
	typst compile "$(DOCS_DIR)/main_results.typ" "$(EXPORT_DIR)/main_results.pdf"
	typst compile "$(DOCS_DIR)/main_guide.typ" "$(EXPORT_DIR)/main_guide.pdf"

##@ Profiling
build-profiling: ## Build opt-level=3 + DWARF + frame-pointers binary for profiling
	cd "$(SERVICE_B_DIR)" && RUSTFLAGS="-C force-frame-pointers=yes" cargo build --profile profiling -p atome-cli

profile: build-profiling ## Run pure-Rust stage profiler across all fine M2-M5 cases
	"$(PROF_BIN)" profile all --fine

profile-fast: build-profiling ## Run fast smoke stage profile across all M2-M5 cases
	"$(PROF_BIN)" profile all --fast

profile-detail: build-profiling ## Run stage + low-level branch breakdown (CASE=all|viz|eigen|deplete|th SCALE=--fine|--fast)
	"$(PROF_BIN)" profile "$(CASE)" $(SCALE) --detail

profile-csv: build-profiling ## Export stage breakdown CSV to $(PERF_OUT_DIR)/stages_$(CASE).csv
	mkdir -p "$(PERF_OUT_DIR)"
	"$(PROF_BIN)" profile "$(CASE)" $(SCALE) --detail --csv "$(PERF_OUT_DIR)/stages_$(CASE).csv"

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
	mkdir -p "$(PERF_OUT_DIR)"
ifeq ($(UNAME_S),Darwin)
	rm -rf "$(PERF_OUT_DIR)/hotspots_$(CASE).trace"
	xcrun xctrace record --template 'Time Profiler' --no-prompt --output "$(PERF_OUT_DIR)/hotspots_$(CASE).trace" --launch -- "$(PROF_BIN)" profile "$(CASE)" $(SCALE) >/dev/null
	xcrun xctrace export --input "$(PERF_OUT_DIR)/hotspots_$(CASE).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="time-profile"]' > "$(PERF_OUT_DIR)/hotspots_$(CASE).xml"
	"$(PROF_BIN)" profile analyze-xctrace "$(PERF_OUT_DIR)/hotspots_$(CASE).xml" --binary "$(PROF_BIN)" --top "$(TOP)" --lines
else
	perf record -F 999 -g --call-graph dwarf -o "$(PERF_OUT_DIR)/perf_$(CASE).data" -- "$(PROF_BIN)" profile "$(CASE)" $(SCALE)
	perf report -i "$(PERF_OUT_DIR)/perf_$(CASE).data" --stdio --no-children --percent-limit 0.5 | sed -n '1,90p'
endif

perf-counters: build-profiling ## Hardware PMU counters, IPC, CPU load & stalls (macOS xctrace or Linux perf stat)
	mkdir -p "$(PERF_OUT_DIR)"
ifeq ($(UNAME_S),Darwin)
	rm -rf "$(PERF_OUT_DIR)/counters_$(CASE).trace"
	xcrun xctrace record --template '$(TRACE_TEMPLATE)' --no-prompt --output "$(PERF_OUT_DIR)/counters_$(CASE).trace" --launch -- "$(PROF_BIN)" profile "$(CASE)" $(SCALE) >/dev/null
	xcrun xctrace export --input "$(PERF_OUT_DIR)/counters_$(CASE).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="time-profile"]' > "$(PERF_OUT_DIR)/counters_tp_$(CASE).xml"
	xcrun xctrace export --input "$(PERF_OUT_DIR)/counters_$(CASE).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="MetricAggregationForProcess"]' > "$(PERF_OUT_DIR)/counters_pmu_$(CASE).xml" 2>/dev/null || : > "$(PERF_OUT_DIR)/counters_pmu_$(CASE).xml"
	xcrun xctrace export --input "$(PERF_OUT_DIR)/counters_$(CASE).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="ProcessCPUUsage"]' > "$(PERF_OUT_DIR)/counters_cpu_$(CASE).xml" 2>/dev/null || : > "$(PERF_OUT_DIR)/counters_cpu_$(CASE).xml"
	xcrun xctrace export --input "$(PERF_OUT_DIR)/counters_$(CASE).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="CoreTypeByProcess"]' > "$(PERF_OUT_DIR)/counters_core_$(CASE).xml" 2>/dev/null || : > "$(PERF_OUT_DIR)/counters_core_$(CASE).xml"
	xcrun xctrace export --input "$(PERF_OUT_DIR)/counters_$(CASE).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="kdebug-counters-with-time-sample"]' > "$(PERF_OUT_DIR)/counters_pmc_$(CASE).xml" 2>/dev/null || : > "$(PERF_OUT_DIR)/counters_pmc_$(CASE).xml"
	xcrun xctrace export --input "$(PERF_OUT_DIR)/counters_$(CASE).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="CountingModeSamples"]' > "$(PERF_OUT_DIR)/counters_stalls_$(CASE).xml" 2>/dev/null || : > "$(PERF_OUT_DIR)/counters_stalls_$(CASE).xml"
	"$(PROF_BIN)" profile analyze-xctrace "$(PERF_OUT_DIR)/counters_tp_$(CASE).xml" \
		--counters "$(PERF_OUT_DIR)/counters_pmu_$(CASE).xml" \
		--cpu-usage "$(PERF_OUT_DIR)/counters_cpu_$(CASE).xml" \
		--core-type "$(PERF_OUT_DIR)/counters_core_$(CASE).xml" \
		--pmc "$(PERF_OUT_DIR)/counters_pmc_$(CASE).xml" \
		--stalls "$(PERF_OUT_DIR)/counters_stalls_$(CASE).xml" \
		--binary "$(PROF_BIN)" --top "$(TOP)" --lines
else
	perf stat -e cycles,instructions,cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses,branch-instructions,branch-misses -- "$(PROF_BIN)" profile "$(CASE)" $(SCALE)
endif

perf-kernel-counters: build-profiling ## Micro-kernel hardware counters & CPU load (KERNEL=spmv|ic0|pcg|tdma|bondarenko|cram [MIN_MS=900])
	mkdir -p "$(PERF_OUT_DIR)"
ifeq ($(UNAME_S),Darwin)
	rm -rf "$(PERF_OUT_DIR)/kcnt_$(KERNEL).trace"
	xcrun xctrace record --template '$(TRACE_TEMPLATE)' --no-prompt --output "$(PERF_OUT_DIR)/kcnt_$(KERNEL).trace" --launch -- "$(PROF_BIN)" profile kernel "$(KERNEL)" $(SCALE) $(if $(ITERS),--iters $(ITERS),--min-ms $(MIN_MS))
	xcrun xctrace export --input "$(PERF_OUT_DIR)/kcnt_$(KERNEL).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="time-profile"]' > "$(PERF_OUT_DIR)/kcnt_tp_$(KERNEL).xml"
	xcrun xctrace export --input "$(PERF_OUT_DIR)/kcnt_$(KERNEL).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="MetricAggregationForProcess"]' > "$(PERF_OUT_DIR)/kcnt_pmu_$(KERNEL).xml" 2>/dev/null || : > "$(PERF_OUT_DIR)/kcnt_pmu_$(KERNEL).xml"
	xcrun xctrace export --input "$(PERF_OUT_DIR)/kcnt_$(KERNEL).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="ProcessCPUUsage"]' > "$(PERF_OUT_DIR)/kcnt_cpu_$(KERNEL).xml" 2>/dev/null || : > "$(PERF_OUT_DIR)/kcnt_cpu_$(KERNEL).xml"
	xcrun xctrace export --input "$(PERF_OUT_DIR)/kcnt_$(KERNEL).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="CoreTypeByProcess"]' > "$(PERF_OUT_DIR)/kcnt_core_$(KERNEL).xml" 2>/dev/null || : > "$(PERF_OUT_DIR)/kcnt_core_$(KERNEL).xml"
	xcrun xctrace export --input "$(PERF_OUT_DIR)/kcnt_$(KERNEL).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="kdebug-counters-with-time-sample"]' > "$(PERF_OUT_DIR)/kcnt_pmc_$(KERNEL).xml" 2>/dev/null || : > "$(PERF_OUT_DIR)/kcnt_pmc_$(KERNEL).xml"
	xcrun xctrace export --input "$(PERF_OUT_DIR)/kcnt_$(KERNEL).trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="CountingModeSamples"]' > "$(PERF_OUT_DIR)/kcnt_stalls_$(KERNEL).xml" 2>/dev/null || : > "$(PERF_OUT_DIR)/kcnt_stalls_$(KERNEL).xml"
	"$(PROF_BIN)" profile analyze-xctrace "$(PERF_OUT_DIR)/kcnt_tp_$(KERNEL).xml" \
		--counters "$(PERF_OUT_DIR)/kcnt_pmu_$(KERNEL).xml" \
		--cpu-usage "$(PERF_OUT_DIR)/kcnt_cpu_$(KERNEL).xml" \
		--core-type "$(PERF_OUT_DIR)/kcnt_core_$(KERNEL).xml" \
		--pmc "$(PERF_OUT_DIR)/kcnt_pmc_$(KERNEL).xml" \
		--stalls "$(PERF_OUT_DIR)/kcnt_stalls_$(KERNEL).xml" \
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
	mkdir -p "$(PERF_OUT_DIR)"
	rm -rf "$(PERF_OUT_DIR)/profile_$(CASE).trace"
	xcrun xctrace record --template 'Time Profiler' --no-prompt --output "$(PERF_OUT_DIR)/profile_$(CASE).trace" --launch -- "$(PROF_BIN)" profile "$(CASE)" $(SCALE)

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
	rm -rf "$(OUT_DIR)" "$(PERF_OUT_DIR)"

clean-opam: ## Run non-destructive opam clean on the local Service A switch (caches/logs/build dirs only)
	@if command -v opam >/dev/null 2>&1 && opam switch list -s 2>/dev/null | grep -Fxq "$(SERVICE_A_DIR)"; then \
		opam clean --switch="$(SERVICE_A_DIR)" --switch-cleanup --logs --download-cache; \
	elif command -v opam >/dev/null 2>&1; then \
		opam clean --logs --download-cache; \
	fi

clean-all: clean clean-opam ## Clean dune, cargo, export/ contents, and opam caches (keeps switch installed)
