.PHONY: help test release retry

# Default bump level is 'patch' unless overridden (e.g. make release BUMP=minor)
BUMP ?= patch

help:
	@echo "Available commands:"
	@echo "  make test        - Run tests using pytest"
	@echo "  make release     - Run tests, bump patch version, tag, and push"
	@echo "  make release BUMP=minor - Run tests, bump minor version, tag, and push"
	@echo "  make retry       - Re-tag the CURRENT version (for failed workflows)"

test:
	@echo "Running tests"
	uv run pytest

release: test
	@echo "Bumping $(BUMP) version"
	uv version --bump $(BUMP)
	@version=$$(uv version | awk '{print $$2}'); \
	git add pyproject.toml uv.lock; \
	git commit -m "Bump version to $$version"; \
	git tag -a v$$version -m "Release v$$version"; \
	git push; \
	git push origin v$$version; \
	echo "Released v$$version"

retry:
    @version=$$(uv version | awk '{print $$2}'); \
	echo "Retrying v$$version" \
	git push --delete origin v$$version || true \
	git tag -d v$$version || true \
	git tag -a v$$version -m "Release v$$version" \
	git push origin v$$version \
	@echo "Retried v$$version"