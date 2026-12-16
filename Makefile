VERSION ?= $(shell git rev-parse --short HEAD 2>/dev/null || echo dev)

.PHONY: build check race notices
build:
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -ldflags '-s -w -X main.version=$(VERSION)' -o bin/vramancer ./cmd/vramancer

check:
	go vet ./...
	go test -count=1 ./...

race:
	go test -race -count=1 ./internal/api ./internal/scheduler ./internal/runtime/...

notices:
	sh scripts/third-party-notices.sh > THIRD_PARTY_NOTICES
