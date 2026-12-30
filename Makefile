.PHONY: app up down data load train chaos recover check test
PYTHON ?= python
DATA ?= data/deepdrid_splits
IMAGENET ?=
DR_TELEMETRY ?= http://localhost:4318
TOKEN = $$(sed -n 's/^CONTROLLER_TOKEN=//p' .env)
TRAIN = CONTROLLER_TOKEN=$(TOKEN) $(PYTHON) hybrid_train.py --split_dir $(DATA) --monitor \
        $(if $(IMAGENET),--imagenet_file $(IMAGENET))

.env:
	@$(PYTHON) -c "import secrets; print('CONTROLLER_TOKEN=' + secrets.token_hex(24)); print('GRAFANA_ADMIN_PASSWORD=' + secrets.token_urlsafe(12))" > .env
	@chmod 600 .env; echo "Created .env with random secrets"

up: .env            ## Start the monitoring stack and wait until it is healthy
	docker compose up -d
	@$(PYTHON) monitoring/check_stack.py
	@echo "Developer dashboard: http://localhost:3000 (user admin, password: GRAFANA_ADMIN_PASSWORD in .env)"

down:               ## Stop the stack (keeps all recorded data)
	docker compose down

data:               ## Download DeepDRiD (about 1 GB) and prepare the splits
	test -d data/DeepDRiD || git clone --depth 1 https://github.com/deepdrdoc/DeepDRiD data/DeepDRiD
	$(PYTHON) prepare_deepdrid.py

train: .env         ## Real monitored training run, writes saved_model/hybrid.pt
	$(TRAIN)

load: .env          ## Demo: short epochs on a few photos, never touches your real model
	$(TRAIN) --allow_chaos --limit 160 --stage1_epochs 2 --stage2_epochs 200 --patience 200 \
	  --out saved_model/demo_hybrid.pt

chaos: .env         ## Demo: multiply the learning rate by 100 in the `make load` run
	@curl -fsS -X POST -H "Authorization: Bearer $(TOKEN)" -d '{"name":"chaos_lr_spike"}' localhost:8008/inject; echo

recover: .env       ## Demo: planned learning rate + best checkpoint
	@curl -fsS -X POST -H "Authorization: Bearer $(TOKEN)" -d '{"name":"restore"}' localhost:8008/inject; echo

check:              ## Prove that metrics, exemplars, logs and traces are arriving
	@$(PYTHON) monitoring/check_stack.py --telemetry

test:
	$(PYTHON) -m pytest tests -q

app:                ## The app for users (http://localhost:8501)
	DR_TELEMETRY=$(DR_TELEMETRY) $(PYTHON) patient_app.py
