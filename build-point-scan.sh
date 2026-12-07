#!/bin/sh
set -eu

exec "$(dirname -- "$0")/build-kernel.sh" point_scan
