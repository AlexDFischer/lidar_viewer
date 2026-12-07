#!/bin/sh
set -eu

case "${1:-}" in
    point_scan|steep_faces) kernel=$1 ;;
    *) printf '%s\n' 'Usage: build-kernel.sh point_scan|steep_faces' >&2; exit 2 ;;
esac

viewer_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
output_dir="$viewer_dir/.cache"
mkdir -p "$output_dir"
output=$(mktemp "$output_dir/${kernel}.XXXXXXXX.so")
trap 'rm -f -- "$output"' EXIT HUP INT TERM

"${CC:-cc}" -std=c11 -O3 -fPIC -ffp-contract=off -Wall -Wextra -shared \
    "$viewer_dir/$kernel.c" -o "$output"
mv -f -- "$output" "$output_dir/$kernel.so"
