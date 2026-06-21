actor_path=$1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
python scripts/model_merger.py merge \
    --backend fsdp \
    --local_dir $actor_path \
    --target_dir $actor_path/huggingface
