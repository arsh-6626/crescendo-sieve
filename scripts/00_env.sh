# source scripts/00_env.sh  before any run
export SEVER_ROOT=/home/kavinder/ARNABI_ARSH/sever
export HF_HOME=/media/kavinder/hdd3/sever/hf
export HF_HUB_DOWNLOAD_TIMEOUT=30
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_HOME" "$SEVER_ROOT/runs" "$SEVER_ROOT/data/bench"

# HF auth: the hub looks for a token under $HF_HOME, which we moved to hdd3.
# Reuse the pre-existing token so gated guards (Llama-Guard-3) are reachable.
if [ -f "$HOME/.cache/huggingface/token" ]; then
  export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi
