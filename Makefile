ROOT := $(CURDIR)
MLX_PY ?= $(ROOT)/.venv/bin/python
MOTRIXGRAD_DIST ?= $(ROOT)/wheels
MTL_DEBUG_LAYER ?= 1

.PHONY: all build verify test clean

all: build

build:
	@if [ -d "$(MOTRIXGRAD_DIST)" ] && ls "$(MOTRIXGRAD_DIST)"/motrixgrad*.whl >/dev/null 2>&1; then \
		echo "Installing MotrixGrad wheels from $(MOTRIXGRAD_DIST) ..."; \
		uv pip install --python "$(MLX_PY)" --reinstall --no-deps \
			--find-links "$(MOTRIXGRAD_DIST)" \
			motrixgrad==0.1.0 motrixgrad-g1-metal==0.1.0; \
	fi
	@$(MAKE) verify

verify:
	@$(MLX_PY) -c "import motrixgrad, motrixgrad.g1 as g1; print('MotrixGrad', motrixgrad.__version__, 'backend=', motrixgrad.active_backend(), 'baked=', g1.DEFAULT_BAKED)"

test:
	MTL_DEBUG_LAYER=$(MTL_DEBUG_LAYER) $(MLX_PY) -m pytest -v tests/

clean:
	rm -rf $(ROOT)/build
