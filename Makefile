# One experiment, four steps. `make all` runs them in order and stops if the
# money gate fails. Only step 3 costs anything (~0.90 USD of Anthropic API).
#
#   make test     verify this repo still reproduces the committed run   (free)
#   make profiles corpus -> eight numbers per author                     (free, CPU)
#   make gate     refuse to spend money if the profiles do not separate  (free, CPU)
#   make generate 300 responses, five arms                              (~0.90 USD)
#   make analyse  blind classifier, leave one question out               (free, CPU)
#   make all      profiles -> gate -> generate -> analyse

PY ?= python
OUT ?= results/new

.PHONY: all test profiles gate generate analyse clean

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

# See the five system prompts without calling anything.
prompts: gate
	$(PY) src/generate.py --gate $(OUT)/gate.json --out $(OUT)/responses.jsonl --dry-run

clean:
	rm -rf $(OUT) .pytest_cache src/__pycache__ tests/__pycache__
