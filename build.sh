#!/usr/bin/env bash
# Build vramcalc.
#
#   ./build.sh            build ./vramcalc for this machine
#   ./build.sh --test     run vet + unit tests first
#   ./build.sh all        cross-compile release binaries into dist/
#   ./build.sh clean      remove build outputs
set -euo pipefail

cd "$(dirname "$0")"

BIN=vramcalc
PKG=./cmd/vramcalc
DIST=dist
LDFLAGS="-s -w"
TARGETS=(
  darwin/arm64
  darwin/amd64
  linux/amd64
  linux/arm64
  windows/amd64
  windows/arm64
)

# Use the installed Go toolchain; never auto-download a newer one.
export GOTOOLCHAIN=local
export CGO_ENABLED=0

run_tests=false
mode=native
for arg in "$@"; do
  case "$arg" in
    --test|-t) run_tests=true ;;
    all|release) mode=all ;;
    clean) mode=clean ;;
    -h|--help)
      sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "unknown argument: $arg (try --help)" >&2
      exit 2
      ;;
  esac
done

if ! command -v go >/dev/null 2>&1; then
  echo "error: go is not installed (need Go 1.23+)" >&2
  exit 1
fi

if [[ "$mode" == clean ]]; then
  rm -rf "$BIN" "$BIN.exe" "$DIST"
  echo "cleaned"
  exit 0
fi

if $run_tests; then
  echo "==> go vet"
  go vet ./...
  echo "==> go test"
  go test ./...
fi

if [[ "$mode" == native ]]; then
  echo "==> building $BIN ($(go env GOOS)/$(go env GOARCH))"
  go build -trimpath -ldflags "$LDFLAGS" -o "$BIN" "$PKG"
  echo "built ./$BIN"
  exit 0
fi

rm -rf "$DIST"
mkdir -p "$DIST"
for target in "${TARGETS[@]}"; do
  os=${target%/*}
  arch=${target#*/}
  out="$DIST/${BIN}-${os}-${arch}"
  [[ "$os" == windows ]] && out+=".exe"
  echo "==> building $out"
  GOOS=$os GOARCH=$arch go build -trimpath -ldflags "$LDFLAGS" -o "$out" "$PKG"
done
echo "binaries in $DIST/:"
ls -lh "$DIST"
