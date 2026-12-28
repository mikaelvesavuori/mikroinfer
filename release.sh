#!/bin/bash
set -euo pipefail

# release.sh vX.Y.Z — the mikro lane shape: one script, three modes.
#
#   ./release.sh vX.Y.Z              bundle (default) — build and stage all
#                                    release objects on THIS machine,
#                                    immediately: fresh release/ staging,
#                                    exact R2 object names, versioned +
#                                    latest + gzip twins + per-lane sums.
#                                    No tagging, no pushing — runnable any
#                                    time, before or after a cut.
#   ./release.sh vX.Y.Z --cut       cut — the publish phase: ship-lane laws
#                                     (on main, clean tree, tag matching
#                                     MIKROINFER_VERSION), the annotated
#                                     tag, and the push that fires
#                                     release.yml. The release lane gates on
#                                     ci.yml for the tagged sha (refuses to
#                                     publish unless green); nothing ships
#                                     from a red pipe.
#   ./release.sh vX.Y.Z --macos      macos — build + publish the darwin arm64
#                                     lane from THIS machine: the tagged tree
#                                     in a temp worktree, make check on the
#                                     built binary, version check, strip, the
#                                     same R2 objects/keys/sums as the CI
#                                     macOS lane (jurisdiction=eu). Hosted
#                                     macOS slots starve at ~15 min on this
#                                     repo (same wall mikro hit); the darwin
#                                     lane is owned by a Mac, not by hope.
#                                     Requires the tag to exist (cut first).
#   --verify / --no-verify           settle the --cut ship-lane prompt
#                                     (--verify runs `make verify`)
#
# as make targets: `make release VER=vX.Y.Z` cuts; `make release-bundle
# VER=vX.Y.Z` bundles; `make release-macos VER=vX.Y.Z` ships the darwin lane.
#
# honest caveats:
#   the linux objects staged here are built with zig cc (x86_64-linux-musl /
#   aarch64-linux-musl, static) — smoke siblings only, NOT for publishing;
#   the shipped linux bytes are the CI-built glibc-static binaries (built,
#   stripped and sanity-checked in ci.yml, downloaded by the release lane).
#   they cannot boot on this host without qemu; container or on-target smoke:
#     docker run --rm -v "$PWD:/repo:ro" alpine /repo/release/mikroinfer_<ver>_<arch>
#   darwin strip CAN touch mach-o, so the darwin object staged here IS the
#   real thing and is what --macos uploads.
#   if both --macos and the CI macos lane run, last upload wins; both are
#   the tagged tree.

die() { echo "release: $*" >&2; exit 1; }

VERSION=""
MODE="bundle"
DO_VERIFY=""
for arg in "$@"; do
  case "$arg" in
    --cut) MODE="cut" ;;
    --bundle) MODE="bundle" ;;
    --macos) MODE="macos" ;;
    --verify) DO_VERIFY=1 ;;
    --no-verify) DO_VERIFY=0 ;;
    -*) die "unrecognized flag: $arg (usage: ./release.sh vX.Y.Z [--cut [--verify|--no-verify] | --bundle | --macos])" ;;
    *) [ -z "$VERSION" ] || die "one version only: '$VERSION' and '$arg'"; VERSION="$arg" ;;
  esac
done
[ -n "$VERSION" ] || die "usage: ./release.sh vX.Y.Z [--cut [--verify|--no-verify] | --bundle | --macos]"

# tag format law: vX.Y.Z — the same shape release.yml triggers on
echo "$VERSION" | grep -qxE 'v[0-9]+\.[0-9]+\.[0-9]+' || die "$VERSION is not a vX.Y.Z tag"

BARE="${VERSION#v}"

# the version single-source: the tag and MIKROINFER_VERSION must agree in
# every phase — the bundle names objects after it, the cut's gate enforces
# it against the tree again, and the release lane greps it against the
# binary
HEADER_VERSION=$(sed -n 's/^#define MIKROINFER_VERSION "\(.*\)"$/\1/p' src/main.c)
[ -n "$HEADER_VERSION" ] || die "no MIKROINFER_VERSION define found in src/main.c"
[ "$HEADER_VERSION" = "$BARE" ] || die "version mismatch: $BARE vs MIKROINFER_VERSION \"$HEADER_VERSION\" in src/main.c — bump the header (its own reviewed commit), then retry"

if [ "$MODE" = "bundle" ]; then
  rm -rf release
  mkdir release
  HOST_OS="$(uname -s)"

  if [ "$HOST_OS" = "Darwin" ]; then
    loc=$(wc -l src/*.c | tail -1 | awk '{print $1}')
    [ "$loc" -le 2500 ] || die "engine LOC budget exceeded ($loc > 2500)"
    echo "bundle: engine LOC $loc (<= 2500)"
    echo "bundle: building darwin arm64 (native)"
    make >/dev/null
    cp build/mikroinfer "release/mikroinfer_${BARE}_macos_arm64"
    strip "release/mikroinfer_${BARE}_macos_arm64"
    bytes=$(stat -f%z "release/mikroinfer_${BARE}_macos_arm64")
    [ "$bytes" -le 153600 ] || die "darwin binary budget exceeded ($bytes > 153600)"
    echo "bundle: darwin binary $bytes bytes (<= 153600)"

    gzip -9 -k "release/mikroinfer_${BARE}_macos_arm64"
    cp "release/mikroinfer_${BARE}_macos_arm64"    "release/mikroinfer_latest_macos_arm64"
    cp "release/mikroinfer_${BARE}_macos_arm64.gz" "release/mikroinfer_latest_macos_arm64.gz"
    (cd release && shasum -a 256 mikroinfer_*_macos_arm64 mikroinfer_*_macos_arm64.gz > "mikroinfer_${BARE}_macos_SHA256SUMS.txt")
  else
    echo "bundle: skipping darwin arm64 (not on a Mac)"
  fi

  if command -v zig >/dev/null 2>&1; then
    echo "bundle: building linux x86_64 + aarch64 (zig cc, smoke siblings)"
    make clean >/dev/null
    make CC="zig cc -target x86_64-linux-musl" >/dev/null
    cp build/mikroinfer "release/mikroinfer_${BARE}_x86_64"
    make clean >/dev/null
    make CC="zig cc -target aarch64-linux-musl" >/dev/null
    cp build/mikroinfer "release/mikroinfer_${BARE}_aarch64"
    gzip -9 -k "release/mikroinfer_${BARE}_x86_64"
    gzip -9 -k "release/mikroinfer_${BARE}_aarch64"
    cp "release/mikroinfer_${BARE}_x86_64"     "release/mikroinfer_latest_x86_64"
    cp "release/mikroinfer_${BARE}_x86_64.gz"  "release/mikroinfer_latest_x86_64.gz"
    cp "release/mikroinfer_${BARE}_aarch64"    "release/mikroinfer_latest_aarch64"
    cp "release/mikroinfer_${BARE}_aarch64.gz" "release/mikroinfer_latest_aarch64.gz"
    (cd release && shasum -a 256 mikroinfer_*_x86_64 mikroinfer_*_x86_64.gz mikroinfer_*_aarch64 mikroinfer_*_aarch64.gz > "mikroinfer_${BARE}_SHA256SUMS.txt")
    make clean >/dev/null
    if [ "$HOST_OS" = "Darwin" ]; then make >/dev/null; fi
  else
    echo "bundle: zig not found — linux objects NOT staged (CI owns them anyway)"
  fi

  echo
  echo "release: bundled $VERSION locally — staged objects (exact R2 names):"
  ls -lh release
  echo
  echo "publish when you're ready: ./release.sh $VERSION --cut"
  echo "the darwin lane can also ship from this machine afterwards: ./release.sh $VERSION --macos"
  exit 0
fi

# ——— the macos lane — build + publish the darwin artifact here ———
if [ "$MODE" = "macos" ]; then
  R2_BUCKET="${R2_BUCKET:-}"
  if [ -z "$R2_BUCKET" ] && command -v gh >/dev/null 2>&1; then
    R2_BUCKET="$(gh variable list 2>/dev/null | awk '$1=="CLOUDFLARE_R2_BUCKET_NAME" {print $2; exit}')"
  fi
  [ -n "$R2_BUCKET" ] || die "R2 bucket unknown — set R2_BUCKET (the repo variable CLOUDFLARE_R2_BUCKET_NAME)"
  git rev-parse -q --verify "refs/tags/$VERSION" >/dev/null || die "tag $VERSION does not exist — cut the release first (./release.sh $VERSION --cut)"
  [ "$(git branch --show-current)" = "main" ] || die "not on main — the macos lane runs on main only"
  [ -z "$(git status --porcelain)" ] || die "working tree dirty — commit or stash first"
  git fetch origin main --quiet
  git merge-base --is-ancestor origin/main main || die "main is behind origin/main — pull first"
  git merge-base --is-ancestor "$VERSION" main || die "tag $VERSION is not an ancestor of main"
  TMPW="$(mktemp -d -t mikroinfer-macos-XXXXXX)"
  trap 'git worktree remove --force "$TMPW" >/dev/null 2>&1; rm -rf "$TMPW"' EXIT
  echo "macos: building $VERSION from the tagged tree in $TMPW"
  git worktree add --detach "$TMPW" "$VERSION" >/dev/null
  ( cd "$TMPW" && make )
  ( cd "$TMPW" && ./build/mikroinfer --version | tee /dev/stderr | grep -qx "mikroinfer $BARE" )
  ( cd "$TMPW" && make check )
  strip "$TMPW/build/mikroinfer"
  rm -rf release
  mkdir release
  cp "$TMPW/build/mikroinfer" "release/mikroinfer_${BARE}_macos_arm64"
  gzip -9 -k "release/mikroinfer_${BARE}_macos_arm64"
  cp "release/mikroinfer_${BARE}_macos_arm64"    "release/mikroinfer_latest_macos_arm64"
  cp "release/mikroinfer_${BARE}_macos_arm64.gz" "release/mikroinfer_latest_macos_arm64.gz"
  ( cd release && shasum -a 256 mikroinfer_*_macos_arm64 mikroinfer_*_macos_arm64.gz > "mikroinfer_${BARE}_macos_SHA256SUMS.txt" )
  ls -lh release
  echo
  echo "macos: uploading to r2 bucket '$R2_BUCKET' (jurisdiction=eu)"
  ( cd release && for f in *; do
      npx --yes wrangler@4.177.0 r2 object put "$R2_BUCKET/$f" --file="$f" --jurisdiction=eu --remote
    done )
  echo
  echo "macos: published the $VERSION darwin lane — mikroinfer_${BARE}_macos_arm64 (+ latest twin, .gz twins, sums)"
  echo "        latest_macos is now the darwin build of the tagged tree"
  # also put the darwin lane on the GitHub release page (mikro's page only
  # carries the x86_64 binary; attach darwin here so the page is complete)
  if command -v gh >/dev/null 2>&1; then
    GH_REPO="$(gh repo view --json nameWithOwner -q .nameWithOwner 2>/dev/null || true)"
    if [ -n "$GH_REPO" ] && gh release view "$VERSION" --repo "$GH_REPO" >/dev/null 2>&1; then
      gh release upload "$VERSION" \
        "release/mikroinfer_${BARE}_macos_arm64" \
        "release/mikroinfer_latest_macos_arm64.gz" \
        "release/mikroinfer_${BARE}_macos_SHA256SUMS.txt" \
        --repo "$GH_REPO" --clobber
      echo "macos: attached darwin objects to the GitHub release page ($GH_REPO)"
    else
      echo "macos: no GitHub release page for $VERSION yet (linux lane creates it) — page not updated"
    fi
  fi
  exit 0
fi

# ——— the cut ———
[ "$(git branch --show-current)" = "main" ] || die "not on main — the tag is cut on main only"
[ -z "$(git status --porcelain)" ] || die "working tree dirty — commit or stash first"
git fetch origin main --quiet
git merge-base --is-ancestor origin/main main || die "main is behind origin/main — pull first"
if git rev-parse -q --verify "refs/tags/$VERSION" >/dev/null 2>&1; then
  die "tag $VERSION already exists"
fi

# the ship lane: cut only after green — the release lane hard-gates on
# ci.yml for the tagged sha, so a red pipe cannot publish anyway
if [ -z "$DO_VERIFY" ]; then
  printf "run 'make verify' first? (needs sibling molnos-eye checkout + its .venv) [y/N] "
  read -r answer || answer=""
  case "$answer" in
    y|Y|yes|YES) DO_VERIFY=1 ;;
    *) DO_VERIFY=0 ;;
  esac
fi
[ "$DO_VERIFY" = "0" ] || make verify

# the tag: annotated
git tag -a "$VERSION" -m "mikroinfer $VERSION"

# push main first (it may carry the bump/notes commit), then the tag —
# the tag push fires release.yml
git push origin main
git push origin "$VERSION"

echo
echo "release: tagged $VERSION and pushed"
echo
echo "the Release action on the tag push gates on ci.yml for the sha —"
echo "green CI ⇒ the CI-built x86_64/aarch64 binaries ship to R2 alongside"
echo "the darwin arm64 lane (rebuilt behind the same gate, or ship it from"
echo "this machine with: ./release.sh $VERSION --macos)"
echo
echo "smoke (after the lane goes green):"
echo "  curl -sSL -o mikroinfer https://releases.mikrosuite.com/mikroinfer_latest_macos_arm64 && chmod +x mikroinfer   # arm64 mac"
echo "  curl -sSL -o mikroinfer https://releases.mikrosuite.com/mikroinfer_latest_x86_64 && chmod +x mikroinfer       # linux x86_64"
echo "  ./mikroinfer --version            # must report: mikroinfer $BARE"
echo "  sha256sum -c mikroinfer_${BARE}_SHA256SUMS.txt  (or shasum -a 256 -c on macOS)"
