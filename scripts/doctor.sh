#!/bin/sh
# A prerequisite check must not download a toolchain or contact a daemon.
set -eu
# Honor the same toolchain selection as the build, using only installed or cached Go.
export GOPROXY=off GONOPROXY=none
failed=0
check() {
	if "$@" >/dev/null 2>&1; then
		printf '[PASS] %s\n' "$label"
	else
		printf '[FAIL] %s\n' "$label"
		failed=1
	fi
}

label='Linux amd64'
check test "$(uname -s -m)" = 'Linux x86_64'
for label in git make python3 go; do check command -v "$label"; done
if command -v go >/dev/null; then
	minimum=$(awk '$1=="go" {print $2}' go.mod)
	version=$(go env GOVERSION 2>/dev/null || true)
	label="Go >= $minimum (selected ${version:-unavailable})"
	check awk -v v="$version" -v min="$minimum" 'BEGIN {
		sub(/^go/, "", v); split(v, a, /[.]/); split(min, b, /[.]/)
		for (i=1; i<=3; i++) if (a[i]+0 != b[i]+0) exit (a[i]+0 < b[i]+0)
	}'
	label='C compiler for race tests'
	compiler=$(go env CC 2>/dev/null || true)
	check command -v "${compiler%% *}"
	label='CGO enabled for race tests'
	check test "$(go env CGO_ENABLED 2>/dev/null || true)" = 1
fi
label='Readable Linux process information'
check test -r /proc/self/stat
label='Readable Linux socket table'
check test -r /proc/self/net/tcp
if command -v python3 >/dev/null; then
	label='Python 3.9+ and pidfd support for local process tests'
	check python3 -I -c 'import os; os.close(os.pidfd_open(os.getpid()))'
fi
if command -v systemd-analyze >/dev/null; then
	echo '[PASS] Optional systemd-analyze'
else
	echo '[SKIP] Optional systemd-analyze unavailable'
fi
if [ "$failed" -eq 0 ]; then echo 'CPU simulation prerequisites available.'; fi
exit "$failed"
