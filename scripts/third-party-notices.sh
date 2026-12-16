#!/bin/sh
# Prints the license and NOTICE files of every module compiled into the
# vramancer binary, for THIRD_PARTY_NOTICES. Apache-2.0 asks for the NOTICE
# texts of its modules to travel with the binaries built from them.
#
# Use make notices to replace the file only after successful generation.
set -eu
cd "$(dirname "$0")/.."
# A pipeline ending in a read loop hides go list failures under POSIX sh.
modules=$(CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go list -mod=readonly -deps \
	-f '{{with .Module}}{{if not .Main}}{{.Path}} {{.Version}} {{.Dir}}{{end}}{{end}}' ./cmd/vramancer)
modules=$(printf '%s\n' "$modules" | LC_ALL=C sort -u)
cat <<'HEAD'
VRAMancer is licensed under the MIT License (see LICENSE). The vramancer
binary also includes the following third-party modules, each under its own
license, reproduced below together with any NOTICE file it ships.
HEAD
while read -r path version dir; do
	[ -n "$dir" ] || exit 1
	printf '\n================================================================================\n'
	printf '%s %s\n' "$path" "$version"
	printf '================================================================================\n'
	licensed=false
	for f in "$dir"/LICENSE* "$dir"/LICENCE* "$dir"/COPYING* "$dir"/NOTICE*; do
		[ -f "$f" ] || continue
		case "${f##*/}" in LICENSE*|LICENCE*|COPYING*) licensed=true ;; esac
		printf '\n--- %s ---\n\n' "$(basename "$f")"
		cat "$f"
	done
	if [ "$licensed" = false ]; then
		echo "Missing license for $path $version" >&2
		exit 1
	fi
done <<EOF
$modules
EOF
