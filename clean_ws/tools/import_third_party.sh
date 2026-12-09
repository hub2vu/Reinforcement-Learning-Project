#!/usr/bin/env bash
# clean_ws - copy the third-party driver packages verbatim into src/third_party (design D3).
#
#   tools/import_third_party.sh            copy what is missing, then (re)write MANIFEST.sha256
#   tools/import_third_party.sh --force    replace the existing copies (inside clean_ws only)
#   tools/import_third_party.sh --check    verify the copies against MANIFEST.sha256 and report
#                                          whether the original sources changed since the import
#
# Run it on each machine (WSL and the Jetson) so the copies match that machine's sources.
# Sources (first existing wins; override with VESC_SRC=<dir> / SLLIDAR_SRC=<dir>):
#   vesc_msgs, vesc_driver : ~/f1tenth_ws/src/f1tenth_system/vesc               (Jetson)
#                            ~/project/F1tenth/f1tenth_ws/src/f1tenth_system/vesc (WSL copy)
#   sllidar_ros2           : ~/sllidar_frequency_20261109  (Jetson, used by the 1112 run)
#                            ~/f1tenth_ws/src/sllidar_ros2, ~/project/F1tenth/f1tenth_ws/src/sllidar_ros2
# Local modifications of the sources are copied as they are (that is the code the car runs) and are
# listed in the manifest. Not copied: .git, backup files (*.bak*, *.before_*, *.orig, *~), __pycache__.
#
# Read-only on the sources: they are read with tar/sha256sum and git (GIT_OPTIONAL_LOCKS=0, so
# `git status` does not refresh the index). Only $CLEAN_WS/src/third_party is written.
set -euo pipefail
export GIT_OPTIONAL_LOCKS=0 LC_ALL=C
CLEAN_WS=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DEST=$CLEAN_WS/src/third_party
MANIFEST=$DEST/MANIFEST.sha256
mode=${1:-copy}
case $mode in copy|--force|--check) ;; *) sed -n '2,20p' "$0"; exit 1 ;; esac

EXCLUDES=(--exclude=.git --exclude='*.bak*' --exclude='*.before_*' --exclude='*.orig' --exclude='*~'
          --exclude=__pycache__ --exclude=.pytest_cache)

pkg_name() { sed -n 's:.*<name>[[:space:]]*\([^<[:space:]]*\)[[:space:]]*</name>.*:\1:p' "$1/package.xml" 2>/dev/null | head -1; }

find_pkg_dir() {   # <root> <package name> -> directory holding that package.xml
  local root=$1 name=$2 f
  [ -d "$root" ] || return 1
  while IFS= read -r f; do
    if [ "$(pkg_name "$(dirname "$f")")" = "$name" ]; then dirname "$f"; return 0; fi
  done < <(find "$root" -maxdepth 4 \( -name build -o -name install -o -name log -o -name .git \) -prune \
             -o -name package.xml -print 2>/dev/null | sort)
  return 1
}

resolve() {        # <override dir or ''> <package name> <candidate roots...>
  local override=$1 name=$2 r; shift 2
  if [ -n "$override" ]; then find_pkg_dir "$override" "$name"; return; fi
  for r in "$@"; do find_pkg_dir "$r" "$name" && return 0; done
  return 1
}

source_tree_hashes() {   # <src dir> -> "hash  relpath" lines with the copy excludes applied
  local src=$1
  (cd "$src" && tar "${EXCLUDES[@]}" -cf - . | tar -tf - | grep -v '/$' | sed 's:^\./::' | sort \
     | while IFS= read -r f; do sha256sum "$f"; done)
}

# ---------------------------------------------------------------- --check
if [ "$mode" = --check ]; then
  [ -f "$MANIFEST" ] || { echo "no $MANIFEST - run tools/import_third_party.sh first"; exit 1; }
  echo "== copies vs MANIFEST.sha256"
  if grep -v '^#' "$MANIFEST" | (cd "$DEST" && sha256sum --check --quiet --strict -); then
    echo "   OK: $(grep -vc '^#' "$MANIFEST") files match"
  else
    echo "   MISMATCH (see above) - the copies were edited; re-import with --force"; rc=1
  fi
  extra=$(cd "$DEST" && find vesc sllidar_ros2 -type f 2>/dev/null | sort \
          | comm -23 - <(grep -v '^#' "$MANIFEST" | sed 's/^[0-9a-f]*  //' | sort))
  [ -z "$extra" ] || { echo "   files not in the manifest:"; echo "$extra" | sed 's/^/     /'; rc=1; }
  echo "== original sources vs copies (has the team's code changed since the import?)"
  while IFS= read -r line; do
    rel=${line#\# source }; rel=${rel%% = *}; src=${line#* = }
    if [ ! -d "$src" ]; then echo "   $rel: source $src not on this machine (skipped)"; continue; fi
    if diff -q <(source_tree_hashes "$src") \
               <(grep -v '^#' "$MANIFEST" | grep "  $rel/" | sed "s:  $rel/:  :" | sort -k2) >/dev/null; then
      echo "   $rel: unchanged ($src)"
    else
      echo "   $rel: CHANGED since import ($src) - review, then: tools/import_third_party.sh --force"
    fi
  done < <(grep '^# source ' "$MANIFEST")
  exit "${rc:-0}"
fi

# ---------------------------------------------------------------- copy
VESC_CANDIDATES=("$HOME/f1tenth_ws/src/f1tenth_system/vesc" "$HOME/project/F1tenth/f1tenth_ws/src/f1tenth_system/vesc")
SLLIDAR_CANDIDATES=("$HOME/sllidar_frequency_20261109" "$HOME/f1tenth_ws/src/sllidar_ros2"
                    "$HOME/project/F1tenth/f1tenth_ws/src/sllidar_ros2")
declare -A SRC
SRC[vesc/vesc_msgs]=$(resolve "${VESC_SRC:-}" vesc_msgs "${VESC_CANDIDATES[@]}") || true
SRC[vesc/vesc_driver]=$(resolve "${VESC_SRC:-}" vesc_driver "${VESC_CANDIDATES[@]}") || true
SRC[sllidar_ros2]=$(resolve "${SLLIDAR_SRC:-}" sllidar_ros2 "${SLLIDAR_CANDIDATES[@]}") || true

missing=0
for rel in vesc/vesc_msgs vesc/vesc_driver sllidar_ros2; do
  if [ -z "${SRC[$rel]}" ]; then echo "ERROR: source for $rel not found (set VESC_SRC / SLLIDAR_SRC)"; missing=1; fi
done
[ $missing = 0 ] || exit 1

mkdir -p "$DEST"
for rel in vesc/vesc_msgs vesc/vesc_driver sllidar_ros2; do
  src=${SRC[$rel]} dst=$DEST/$rel
  case "$dst" in "$DEST"/?*) ;; *) echo "refusing to write outside $DEST"; exit 1 ;; esac
  if [ -e "$dst" ]; then
    if [ "$mode" != --force ]; then echo "  keep  $rel (already copied; --force replaces it)"; continue; fi
    rm -rf -- "$dst"
  fi
  mkdir -p "$dst"
  tar -C "$src" "${EXCLUDES[@]}" -cf - . | tar -C "$dst" -xf -
  echo "  copy  $rel  <-  $src"
done

provenance() {     # <src dir> -> manifest comment lines
  local src=$1 top rev
  if top=$(git -C "$src" rev-parse --show-toplevel 2>/dev/null); then
    rev=$(git -C "$src" rev-parse HEAD 2>/dev/null || echo '?')
    echo "#   git $top @ $rev"
    git -C "$src" status --short --untracked-files=no -- . 2>/dev/null | sed 's/^/#     local change: /'
  else
    echo "#   (not a git checkout)"
  fi
}

{
  echo "# clean_ws third_party manifest - verbatim copies, do not edit (design D3)"
  echo "# written $(date -Iseconds) on $(hostname) by tools/import_third_party.sh"
  echo "# verify: tools/import_third_party.sh --check"
  for rel in vesc/vesc_msgs vesc/vesc_driver sllidar_ros2; do
    echo "# source $rel = ${SRC[$rel]}"
    provenance "${SRC[$rel]}"
  done
  (cd "$DEST" && find vesc sllidar_ros2 -type f -print0 | sort -z | xargs -0 sha256sum)
} > "$MANIFEST.tmp"
mv "$MANIFEST.tmp" "$MANIFEST"
echo "  wrote $MANIFEST ($(grep -vc '^#' "$MANIFEST") files)"
grep '^#' "$MANIFEST" | sed 's/^/  /'
