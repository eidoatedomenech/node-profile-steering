# One experiment, four steps. `make all` runs them in order and stops if the gate
# fails. `generate` is the only step that calls the API.
#
#   make test      verify this repo still reproduces the committed run
#   make all       profiles -> gate -> generate -> analyse
#   make prompts   print the five system prompts, call nothing
#   make figure    redraw the node graphs from a gate.json

PY ?= python
OUT ?= results/new

.PHONY: all test profiles gate generate analyse figure clean

all: analyse

test:
	$(PY) -m pytest tests -q

profiles:
	$(PY) src/profiles.py \
	  --corpus twain=data/twain_death_of_jean.txt \
	  --corpus martineau=data/martineau_sick_room.txt \
	  --halves --out $(OUT)/profiles.json

gate: profiles
	$(PY) src/gate.py --profiles $(OUT)/profiles.json --out $(OUT)/gate.json

generate: gate
	$(PY) src/generate.py --gate $(OUT)/gate.json --out $(OUT)/responses.jsonl

analyse: generate
	$(PY) src/analyse.py --responses $(OUT)/responses.jsonl --out $(OUT)/analysis.json

figure:
	$(PY) src/figure.py --gate results/run1/gate.json --out results/run1/brains.png

# See the five system prompts without calling anything.
prompts: gate
	$(PY) src/generate.py --gate $(OUT)/gate.json --out $(OUT)/responses.jsonl --dry-run

clean:
	rm -rf $(OUT) .pytest_cache src/__pycache__ tests/__pycache__
