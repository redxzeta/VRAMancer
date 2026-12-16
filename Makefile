VERSION ?= $(shell git rev-parse --short HEAD 2>/dev/null || echo dev)

.PHONY: help context doctor build check race smoke bench verify notices
build: ## Build the Linux amd64 binary in bin/
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -ldflags '-s -w -X main.version=$(VERSION)' -o bin/vramancer ./cmd/vramancer

help: ## Show local commands
	@awk -F ':.*## ' '/^[a-z]+:.*## / {printf "  make %-9s %s\n", $$1, $$2}' Makefile

context: ## Show checkout and source navigation without contacting services
	@sh scripts/context.sh

doctor: ## Check local development prerequisites without installing anything
	@sh scripts/doctor.sh

check: ## Check documentation, vet and run uncached tests
	python3 -I scripts/check-docs.py
	go vet ./...
	go test -count=1 ./...

race: ## Exercise concurrency-sensitive packages under the race detector
	go test -race -count=1 ./internal/api ./internal/scheduler ./internal/runtime/...

smoke: build ## Exercise the built CLI and daemon in an isolated CPU simulation
	python3 -I scripts/smoke.py

bench: ## Measure scheduler planning and queue allocations
	go test -run '^$$' -bench BenchmarkAudit -benchmem ./internal/scheduler

# Separate invocations preserve ordering even with make -j.
verify: ## Run doctor, check, race, build and smoke in sequence
	@$(MAKE) --no-print-directory doctor
	@$(MAKE) --no-print-directory check
	@$(MAKE) --no-print-directory race
	@$(MAKE) --no-print-directory smoke

notices: ## Regenerate third-party notices after dependency changes
	@set -eu; tmp=$$(mktemp ./THIRD_PARTY_NOTICES.XXXXXX); \
	trap 'rm -f "$$tmp"' EXIT; \
	sh scripts/third-party-notices.sh > "$$tmp"; \
	chmod 0644 "$$tmp"; mv "$$tmp" THIRD_PARTY_NOTICES
