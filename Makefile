.DEFAULT_GOAL := help

PROJECT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
PYTHON ?= $(PROJECT)/.venv/bin/python
NAME ?= moemults_common
CONFIG ?= $(PROJECT)/configs/$(NAME).json
WORKLOAD ?= $(PROJECT)/../experiments/workloads/$(NAME)
RESULTS ?= $(PROJECT)/../experiments/results/$(NAME)
CASE_ID ?= 0
SUCCESS ?= bhns_tidal_disruption
VARIANT ?= hpreece
DESTINATION ?= $(PROJECT)/.runtimes/$(VARIANT)
JOBS ?= 2
TESTS ?= $(PROJECT)/tests
WORKERS ?= 10
RETRY_NAME ?= $(NAME)_retry
RETRY_OUT ?= $(PROJECT)/../experiments/workloads/$(RETRY_NAME)
RETRY_RESULTS ?= $(PROJECT)/../experiments/results/$(NAME)
RETRY_TIMEOUT ?= 1800

.PHONY: help validate generate run-case run parallel retry-workload replay-cases e2e analyze status prepare-mse test

help:
	@printf '%s\n' \
	  'Usage: make -C population-synthesis-eccentric-bhns <target> [NAME=moemults_common] [VARIABLE=value]' \
	  '' \
	  'validate     Validate CONFIG without generating a workload' \
	  'generate     Generate workload at the output path specified inside CONFIG' \
	  'run-case     Run one WORKLOAD case (CASE_ID=0 by default)' \
	  'run          Run/resume WORKLOAD serially into RESULTS (foreground)' \
	  'parallel     Run WORKLOAD with bounded local parallelism (WORKERS=10)' \
	  'retry-workload  Export timeout/crash cases to a longer-timeout workload' \
	  'replay-cases Low-priority replay of CASE_IDS with event PDFs and no practical timeout' \
	  'e2e          Validate CONFIG, generate a NEW workload, then run the full batch' \
	  'analyze      Summarize yields (SUCCESS=bhns_tidal_disruption by default)' \
	  'status       Print RESULTS/batch_status.json' \
	  'prepare-mse  Build VARIANT into a NEW DESTINATION (JOBS=2)' \
	  'test         Run pytest (TESTS=tests)' \
	  '' \
	  'NAME sets default CONFIG, WORKLOAD and RESULTS paths; it does not edit the JSON.' \
	  'Match WORKLOAD to CONFIG.output; all relative paths are project-root relative.' \
	  'Overrides: PYTHON CONFIG WORKLOAD RESULTS CASE_ID SUCCESS VARIANT DESTINATION JOBS TESTS' \
	  'Campaign overrides: WORKERS RETRY_NAME RETRY_OUT RETRY_RESULTS RETRY_TIMEOUT' \
	  'Example: make -C population-synthesis-eccentric-bhns validate NAME=moemults_common_100_e08_t2' \
	  'Example: make -C population-synthesis-eccentric-bhns analyze NAME=my_run SUCCESS="bhns_eccentric bhns_tidal_disruption"'

validate:
	cd "$(PROJECT)" && "$(PYTHON)" -m bhns_scatter.workload.generate --config "$(CONFIG)" --validate-only

generate:
	cd "$(PROJECT)" && "$(PYTHON)" -m bhns_scatter.workload.generate --config "$(CONFIG)"

run-case:
	cd "$(PROJECT)" && "$(PYTHON)" -m bhns_scatter.workload.run --workload "$(WORKLOAD)" --out "$(RESULTS)" --case-id "$(CASE_ID)"

run:
	cd "$(PROJECT)" && "$(PYTHON)" -m bhns_scatter.workload.batch --workload "$(WORKLOAD)" --out "$(RESULTS)"

parallel:
	cd "$(PROJECT)" && "$(PYTHON)" -m bhns_scatter.workload.parallel --workload "$(WORKLOAD)" --out "$(RESULTS)" --workers "$(WORKERS)"

retry-workload:
	cd "$(PROJECT)" && "$(PYTHON)" -m bhns_scatter.workload.retry --source-workload "$(WORKLOAD)" --status "$(RETRY_RESULTS)/batch_status.json" --out "$(RETRY_OUT)" --wall-time-max-s "$(RETRY_TIMEOUT)"

replay-cases:
	cd "$(PROJECT)" && nice -n 15 "$(PYTHON)" -m bhns_scatter.workload.replay --workload "$(WORKLOAD)" --case-id $(CASE_IDS) --out "$(RESULTS)"

e2e:
	$(MAKE) -f "$(PROJECT)/Makefile" validate
	$(MAKE) -f "$(PROJECT)/Makefile" generate
	$(MAKE) -f "$(PROJECT)/Makefile" run

analyze:
	cd "$(PROJECT)" && "$(PYTHON)" -m bhns_scatter.analysis.rates --workload "$(WORKLOAD)" --results "$(RESULTS)" --success $(SUCCESS)

status:
	cd "$(PROJECT)" && "$(PYTHON)" -m json.tool "$(RESULTS)/batch_status.json"

prepare-mse:
	cd "$(PROJECT)" && "$(PYTHON)" -m bhns_scatter.mse_interface.prepare --variant "$(VARIANT)" --destination "$(DESTINATION)" --jobs "$(JOBS)"

test:
	cd "$(PROJECT)" && "$(PYTHON)" -m pytest $(TESTS) -q
