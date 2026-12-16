#!/bin/sh
# Prints the license and NOTICE files of every module compiled into the
# vramancer binary, for THIRD_PARTY_NOTICES. Apache-2.0 asks for the NOTICE
# texts of its modules to travel with the binaries built from them.
#
#   scripts/third-party-notices.sh > THIRD_PARTY_NOTICES
set -eu
cd "$(dirname "$0")/.."
cat <<'HEAD'
VRAMancer is licensed under the MIT License (see LICENSE). The vramancer
binary also includes the following third-party modules, each under its own
license, reproduced below together with any NOTICE file it ships.
HEAD
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go list -deps \
		-f '{{with .Module}}{{if not .Main}}{{.Path}} {{.Version}} {{.Dir}}{{end}}{{end}}' ./cmd/vramancer |
	sort -u |
	while read -r path version dir; do
		printf '\n================================================================================\n'
		printf '%s %s\n' "$path" "$version"
		printf '================================================================================\n'
		for f in "$dir"/LICENSE* "$dir"/LICENCE* "$dir"/COPYING* "$dir"/NOTICE*; do
			[ -f "$f" ] || continue
			printf '\n--- %s ---\n\n' "$(basename "$f")"
			cat "$f"
		done
	done
