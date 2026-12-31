#!/usr/bin/env bash
# Fetches Kiln the way an external project would and builds this consumer against it.
# `zig fetch` keeps only `build.zig.zon`'s `.paths`, so a file missing from the package fails here.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$(mktemp -d)"
work="$(cd "$work" && pwd)"
trap 'rm -rf "$work"' EXIT
export ZIG_LOCAL_PKG_DIR="$work/pkg"

cd "$root"

# No contributor's home path in any tracked file, binaries included. `git grep` exits 1 on no match;
# any other failure must not read as clean.
rc=0
git grep -nE '/(home|Users)/[A-Za-z0-9._-]+/' -- . ':(exclude)test/consumer/check.sh' >"$work/home-paths" || rc=$?
if [[ "$rc" != 1 ]]; then
    echo "error: hardcoded home paths in tracked files (git grep exit $rc):" >&2
    cat "$work/home-paths" >&2
    exit 1
fi

# README's install command must name the version in `build.zig.zon`.
version="$(sed -nE 's/^ *\.version = "([^"]+)",$/\1/p' build.zig.zon)"
readme_tags="$(sed -nE 's|^.*zig fetch --save git\+https://github\.com/0xBreadguy/kiln#([^[:space:]`]+).*$|\1|p' README.md | sort -u)"
if [[ -z "$version" || "$readme_tags" != "v$version" ]]; then
    echo "error: README.md 'zig fetch' tag '$readme_tags' does not match build.zig.zon version 'v$version'" >&2
    exit 1
fi

# Tracked files only, here and in the package: a file that was never `git add`ed must not pass.
git ls-files -z | tar --null -T - -czf "$work/kiln.tar.gz"
tar -xzf "$work/kiln.tar.gz" -C "$work" test/consumer

cd "$work/test/consumer"
zig fetch --save=kiln "$work/kiln.tar.gz"
zig build check --summary all

cd "$ZIG_LOCAL_PKG_DIR"/kiln-*/
for notice in LICENSE THIRD_PARTY_NOTICES.md assets/fonts/OFL.txt; do
    if [[ ! -s "$notice" ]]; then
        echo "error: package is missing $notice" >&2
        exit 1
    fi
done

# A symlink could resolve outside the package, and every relative inline link in a packaged doc
# must resolve inside it.
broken="$(find . -type l)"
while IFS= read -r -d '' doc; do
    while IFS= read -r link; do
        target="${link#*[\"(]}"
        [[ -e "$(dirname "$doc")/${target%?}" ]] || broken+=$'\n'"$doc -> ${target%?}"
    done < <(grep -oE '(\]\(|(src|srcset|href)=")[^)"#: ]+[)"# ]' "$doc")
done < <(find . -name '*.md' -print0)
if [[ -n "$broken" ]]; then
    echo "error: packaged symlinks or links to unpackaged files: $broken" >&2
    exit 1
fi
