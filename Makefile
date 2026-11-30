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

.PHONY: help validate generate run-case run e2e analyze status prepare-mse test

help:
	@printf '%s\n' \
	  'Usage: make -C population-synthesis-eccentric-bhns <target> [NAME=moemults_common] [VARIABLE=value]' \
	  '' \
	  'validate     Validate CONFIG without generating a workload' \
	  'generate     Generate workload at the output path specified inside CONFIG' \
	  'run-case     Run one WORKLOAD case (CASE_ID=0 by default)' \
	  'run          Run/resume WORKLOAD serially into RESULTS (foreground)' \
	  'e2e          Validate CONFIG, generate a NEW workload, then run the full batch' \
	  'analyze      Summarize yields (SUCCESS=bhns_tidal_disruption by default)' \
	  'status       Print RESULTS/batch_status.json' \
	  'prepare-mse  Build VARIANT into a NEW DESTINATION (JOBS=2)' \
	  'test         Run pytest (TESTS=tests)' \
	  '' \
	  'NAME sets default CONFIG, WORKLOAD and RESULTS paths; it does not edit the JSON.' \
	  'Match WORKLOAD to CONFIG.output; all relative paths are project-root relative.' \
	  'Overrides: PYTHON CONFIG WORKLOAD RESULTS CASE_ID SUCCESS VARIANT DESTINATION JOBS TESTS' \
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
