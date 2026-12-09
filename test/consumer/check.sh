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

# Every relative inline link in a packaged doc must resolve inside the package.
cd "$ZIG_LOCAL_PKG_DIR"/kiln-*/
broken=0
while IFS=: read -r doc link; do
    target="${link#*[\"(]}"
    if [[ ! -e "$(dirname "$doc")/${target%?}" ]]; then
        echo "error: $doc links to ${target%?}, which is not packaged" >&2
        broken=1
    fi
done < <(grep -rHoE --include='*.md' '(\]\(|(src|srcset|href)=")[^)"#: ]+[)"# ]' .)
exit "$broken"
