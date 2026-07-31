#!/bin/bash
# One-shot data prep for aero-realtime training.
#
# Pulls every dataset from Hugging Face into a workspace that mirrors the blob
# layout, recursively extracts archives, and drops the parquet manifests in
# place. Re-running is cheap: finished datasets are skipped via marker files.
#
#   bash scripts/prep_aero_realtime_data.sh --dest /scratch/aero-ws/data
#   bash scripts/prep_aero_realtime_data.sh --dest /scratch/aero-ws/data --only egoit,parquet
#
# Resulting layout (what the stage1/stage2 configs expect):
#
#   <dest>/LLaVA-Video-178K/{academic_source,liwei_youtube_videos,ActivityNet-QA,
#                            NextQA,perception_test,...}/...
#   <dest>/LLaVA-Video-178K/lmms_engine_parquet/*.parquet
#   <dest>/Livecc_sft/video/youtube/...
#   <dest>/Livecc_sft/lmms_engine_parquet/*.parquet
#   <dest>/EgoIT-99K/{ADL,ChardesEgo,EGTEA,Ego4d,EgoProceL,EgoTask,EpicKitchens,
#                     HoloAssist,IndustReal}/...
#   <dest>/EgoIT-99K/tts_data/EgoIT/*.wav
#   <dest>/EgoIT-99K/lmms_engine_parquet/*.parquet
#   <dest>/qaego4d/qaego4d/*.mp4
#   <dest>/qaego4d/tts_data/qaego4d_realtime/*.wav
#   <dest>/qaego4d/sft_parquet/*.parquet
#
# Everything that is not on an official HF release (qaego4d videos, all TTS
# audio, and the parquet manifests) lives in a single self-packaged repo that
# mirrors that same layout at its root, so a plain snapshot download into
# <dest> lands each file in the right place:
#
#   <assets repo>/qaego4d/qaego4d_videos_*.tar     -> qaego4d/*.mp4
#   <assets repo>/qaego4d/qaego4d_tts_*.tar        -> tts_data/qaego4d_realtime/*.wav
#   <assets repo>/qaego4d/sft_parquet/*.parquet
#   <assets repo>/EgoIT-99K/egoit_tts_*.tar        -> tts_data/EgoIT/*.wav
#   <assets repo>/EgoIT-99K/lmms_engine_parquet/*.parquet
#   <assets repo>/LLaVA-Video-178K/lmms_engine_parquet/*.parquet
#   <assets repo>/Livecc_sft/lmms_engine_parquet/*.parquet

set -euo pipefail

# --- Hugging Face sources -------------------------------------------------
# Official releases.
LLAVA_REPO="lmms-lab/LLaVA-Video-178K"
EGOIT_REPO="lmms-lab/EgoIT-99K"
LIVECC_REPO="chenjoya/Live-WhisperX-526K"
# Self-packaged: qaego4d videos + all TTS audio + the parquet manifests.
ASSETS_REPO="${AERO_ASSETS_REPO:-kcz358/aero-realtime-data}"

ALL_DATASETS=(llava egoit livecc assets)

DEST=""
ONLY=""
JOBS=8
KEEP_ARCHIVES=false
FORCE=false

usage() {
    cat <<'USAGE'
Usage: prep_aero_realtime_data.sh --dest DIR [options]

  -d, --dest DIR       Data root to populate (mirrors the blob data/ layout).
      --only LIST      Comma-separated subset of: llava,egoit,livecc,assets
      --jobs N         Parallel extraction jobs (default: 8).
      --keep-archives  Do not delete archives after extracting.
      --force          Re-download even if the dataset is already marked done.

Env overrides: AERO_ASSETS_REPO, HF_TOKEN.
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -d|--dest) DEST="$2"; shift 2 ;;
        --only) ONLY="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --keep-archives) KEEP_ARCHIVES=true; shift ;;
        --force) FORCE=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

[[ -n "$DEST" ]] || { echo "--dest is required" >&2; usage; exit 1; }

if command -v hf >/dev/null; then
    HF_DOWNLOAD=(hf download)
elif command -v huggingface-cli >/dev/null; then
    HF_DOWNLOAD=(huggingface-cli download)
else
    echo "neither 'hf' nor 'huggingface-cli' found; pip install huggingface_hub" >&2
    exit 1
fi

if [[ -n "$ONLY" ]]; then
    IFS=',' read -r -a DATASETS <<< "$ONLY"
else
    DATASETS=("${ALL_DATASETS[@]}")
fi

mkdir -p "$DEST"
MARKER_DIR="${DEST}/.prep"
mkdir -p "$MARKER_DIR"

# --- helpers --------------------------------------------------------------

dataset_spec() {
    # echoes "<repo> <target subdir>" for a dataset name
    case "$1" in
        llava)   echo "${LLAVA_REPO} LLaVA-Video-178K" ;;
        egoit)   echo "${EGOIT_REPO} EgoIT-99K" ;;
        livecc)  echo "${LIVECC_REPO} Livecc_sft" ;;
        assets)  echo "${ASSETS_REPO} ." ;;
        *) return 1 ;;
    esac
}

extract_archives() {
    local root="$1" round archives
    for round in 1 2 3 4 5; do
        archives="$(find "$root" \( -name '*.tar.gz' -o -name '*.tgz' -o -name '*.tar' -o -name '*.zip' \) -type f)"
        if [[ -z "$archives" ]]; then
            [[ "$round" == 1 ]] && echo "  no archives to extract"
            return
        fi
        echo "  round ${round}: extracting $(wc -l <<< "$archives") archive(s) with ${JOBS} jobs"
        export KEEP_ARCHIVES
        printf '%s\n' "$archives" | xargs -P "$JOBS" -I {} bash -c '
            archive="$1"
            case "$archive" in
                *.zip) unzip -oq "$archive" -d "$(dirname "$archive")" ;;
                *)     tar -xf "$archive" -C "$(dirname "$archive")" ;;
            esac
            [[ "$KEEP_ARCHIVES" == true ]] || rm -f "$archive"
        ' _ {}
        # --keep-archives would make the loop spin forever on the same files.
        [[ "$KEEP_ARCHIVES" == true ]] && return
    done
    echo "  warning: archives still present after 5 extraction rounds" >&2
}

check_repo() {
    # `hf download` silently returns the existing local_dir when a repo is
    # unreachable, so probe the API before trusting the download.
    local repo="$1" code auth=()
    [[ -n "${HF_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer ${HF_TOKEN}")
    code="$(curl -s -o /dev/null -w '%{http_code}' "${auth[@]}" \
        "https://huggingface.co/api/datasets/${repo}/revision/main")"
    [[ "$code" == "200" ]] || {
        echo "cannot access dataset repo ${repo} (HTTP ${code}); check the id and HF_TOKEN" >&2
        return 1
    }
}

prep_dataset() {
    local name="$1" repo target dir marker spec
    spec="$(dataset_spec "$name")" || {
        echo "unknown dataset: $name (expected one of: ${ALL_DATASETS[*]})" >&2; exit 1
    }
    read -r repo target <<< "$spec"

    marker="${MARKER_DIR}/${name}.done"
    if [[ -f "$marker" && "$FORCE" == false ]]; then
        echo "[$name] already prepared (${marker}), skipping"
        return
    fi

    if [[ "$repo" == TODO-* ]]; then
        echo "[$name] repo id is still a placeholder (${repo}); set AERO_ASSETS_REPO" >&2
        exit 1
    fi
    check_repo "$repo" || exit 1

    if [[ "$target" == "." ]]; then
        dir="$DEST"
    else
        dir="${DEST}/${target}"
    fi
    mkdir -p "$dir"

    echo "[$name] downloading ${repo} -> ${dir}"
    "${HF_DOWNLOAD[@]}" "$repo" --repo-type dataset --local-dir "$dir"

    echo "[$name] extracting archives under ${dir}"
    extract_archives "$dir"

    date -Iseconds > "$marker"
    echo "[$name] done"
}

for name in "${DATASETS[@]}"; do
    prep_dataset "$name"
done

cat <<EOF

Data root ready: ${DEST}
EOF
