# Source from the host scripts after initializing the Docker args array.
repo=$(realpath "$(dirname "${BASH_SOURCE[0]}")/../../../..")
target=/opt/swift-deepspeed/ms-swift-model-aware-mfu
for part in swift examples/ascend/train/qwen3_vl examples/ascend/train/qwen3_5; do
    [[ -d "$repo/$part" ]] || { echo "Missing $part. Run from a full ms-swift checkout." >&2; exit 1; }
    args+=(-v "$repo/$part:$target/$part:ro")
done
