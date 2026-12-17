#!/bin/sh
# Downloads every sample listed in originals.md into originals/, at its listed version.
# Skips samples already there. Needs curl and tar.
# SPDX-License-Identifier: GPL-2.0-or-later
set -eu
here=$(cd "$(dirname "$0")" && pwd)
grep -o '^| [^|]* | https://[^ ]*\.tar\.gz' "$here/originals.md" |
while read -r _ name _ url; do
    dir="$here/originals/$name"
    if [ -e "$dir" ]; then echo "skip  $name"; continue; fi
    mkdir -p "$dir"
    curl -fsSL "$url" | tar -xz -C "$dir" --strip-components=1
    echo "got   $name"
done
