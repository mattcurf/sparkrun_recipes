#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
revision=ed033551831fb4e8e1031647b4cd2f475f0208e5
profile=experiments/2026-10-26-spark-ds41f-candidate/candidate-54/tp4-switched.json
base_tag=spark-ds41f:candidate-54
tag=spark-ds41f:candidate-54-reasoning-20261112
patch_sha256=908e8fc3205f8e9f1c502b1be995630bd8db4083485a3c7e381a13a4a95962c8
recipe_dir=$(cd "$(dirname "$0")" && pwd)
source_dir=${SPARK_DS41F_SOURCE:-$HOME/.cache/sparkrun-build/spark-ds41f-candidate-54}
mode=${1:---prepare-only}
case "$mode" in
  --prepare-only|--build) ;;
  *) echo "Usage: $0 [--prepare-only|--build]" >&2; exit 2 ;;
esac
echo "$patch_sha256  $recipe_dir/patches/dspark-thinking-budget.patch" | sha256sum --check --quiet
if [[ ! -e "$source_dir/.git" ]]; then
  git clone https://github.com/christopherowen/spark-ds41f.git "$source_dir"
  git -C "$source_dir" checkout --detach "$revision"
fi
[[ $(git -C "$source_dir" rev-parse HEAD) == "$revision" ]] || {
  echo "Source revision differs from $revision; refusing to overwrite it" >&2; exit 1;
}
[[ -z $(git -C "$source_dir" status --porcelain) ]] || {
  echo "Source checkout is dirty; refusing to build" >&2; exit 1;
}
# Build tooling requires a map even though prepare/build do not deploy nodes.
# This ignored example is ONLY for image building, never for cluster start/sync.
if [[ ! -e "$source_dir/config/nodes-switched.local.json" ]]; then
  cp "$source_dir/config/examples/nodes-switched.json" "$source_dir/config/nodes-switched.local.json"
fi
# Signed git-am commits would change the exact patch heads upstream verifies.
# Scope this to child Git processes; leave the user's signing settings intact.
index=${GIT_CONFIG_COUNT:-0}
export "GIT_CONFIG_KEY_$index=commit.gpgsign" "GIT_CONFIG_VALUE_$index=false"
export GIT_CONFIG_COUNT=$((index + 1))
cd "$source_dir"
# The profile selects candidate-54's lock; without it, prepare uses the 1107 lock.
bin/spark --cluster-config "$profile" build prepare
bin/spark --cluster-config "$profile" build check
if [[ "$mode" == --build ]]; then
  # Upstream refuses live inference and enforces its memory guard; never bypass it.
  if ! docker image inspect "$base_tag" >/dev/null 2>&1; then
    bin/spark --cluster-config "$profile" build image --tag "$base_tag" --max-compile-jobs 2 --apply
  fi
  base_tree=$(docker image inspect "$base_tag" --format '{{index .Config.Labels "local.spark-ds41f.vllm.tree"}}')
  [[ "$base_tree" == ad2dc11f613f7ab5135648b695edc90762327459 ]] || {
    echo "$base_tag has vLLM tree $base_tree, not candidate-54's" >&2; exit 1;
  }
  ! docker image inspect "$tag" >/dev/null 2>&1 || { echo "$tag already exists" >&2; exit 1; }
  docker build --pull=false -t "$tag" "$recipe_dir/patches"
fi
