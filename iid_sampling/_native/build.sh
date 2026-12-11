#!/bin/sh
# Build the C99 core used by the ctypes backend.
set -e
cd "$(dirname "$0")"
if command -v gcc >/dev/null 2>&1; then
    CC=gcc
else
    CC=cc
fi
"$CC" -O2 -std=c99 -Wall -Wextra -fPIC -shared native.c -o libiidplan.so
echo "built $PWD/libiidplan.so"
