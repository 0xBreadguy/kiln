#!/usr/bin/env bash
# Fetches Kiln the way an external project would and builds this consumer against it.
# `zig fetch` keeps only `build.zig.zon`'s `.paths`, so a file missing from the package fails here.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$(mktemp -d)"
work="$(cd "$work" && pwd)"
trap 'rm -rf "$work"' EXIT
export ZIG_LOCAL_PKG_DIR="$work/pkg"

# Tracked files only, here and in the package: a file that was never `git add`ed must not pass.
cd "$root"
git ls-files -z | tar --null -T - -czf "$work/kiln.tar.gz"
tar -xzf "$work/kiln.tar.gz" -C "$work" test/consumer

cd "$work/test/consumer"
zig fetch --save=kiln "$work/kiln.tar.gz"
zig build check --summary all

# A symlink could resolve outside the package, and every relative inline link in a packaged doc
# must resolve inside it.
cd "$ZIG_LOCAL_PKG_DIR"/kiln-*/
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
