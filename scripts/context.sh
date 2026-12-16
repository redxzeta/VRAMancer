#!/bin/sh
# Keep this local even in a partial clone. Avoid refreshing the index or
# printing remotes, commit messages, environment or untracked filenames.
set -eu
export GIT_OPTIONAL_LOCKS=0 GIT_NO_LAZY_FETCH=1
repo_git() { git -c core.fsmonitor=false "$@"; }

head=$(repo_git rev-parse --short HEAD)
branch=$(repo_git symbolic-ref --short -q HEAD || printf 'detached')
changes=$(repo_git status --porcelain --untracked-files=normal --ignore-submodules=all)
state=clean
if [ -n "$changes" ]; then state=dirty; fi
printf 'VRAMancer | %s @ %s | %s\n' "$branch" "$head" "$state"
awk '$1 == "module" || $1 == "go" || $1 == "toolchain"' go.mod
printf 'Recent revisions  '
repo_git log -3 --format=%h | paste -sd ' ' -
printf 'Changed source directories (tracked)\n'
paths=$(repo_git diff --no-ext-diff --no-textconv --no-renames --name-only HEAD -- cmd/ internal/ scripts/ docs/)
printf '%s\n' "$paths" | awk -F/ 'NF>1 {sub("/[^/]+$", ""); if (!seen[$0]++) print "  " $0; n++} END {if (!n) print "  none"}'
cat <<'TEXT'

One operator | Linux amd64 | NVIDIA or CPU simulation | llama.cpp
HTTP -> scheduler event loop -> grants -> runtime -> step results
Read AGENTS.md and ROADMAP.md, then docs/architecture.md and docs/invariants.md.
Recipes in docs/development.md and docs/troubleshooting.md.
Start with make doctor. Use make help for targets and make verify for validation.
TEXT
