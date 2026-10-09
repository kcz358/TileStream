"""ProactiveVideoQA task for the Aero stream runtime."""

from aero_realtime.eval.tasks.proactive_video_qa.media import (
    DATASET_REPO_ID,
    DATASET_REVISION,
    DOMAINS,
    ProactiveVideoQAMedia,
)
from aero_realtime.eval.tasks.proactive_video_qa.sandbox import (
    PROACTIVE_VIDEO_QA_METRIC,
    ProactiveVideoQATask,
    parse_answer_state,
)

__all__ = [
    "DATASET_REPO_ID",
    "DATASET_REVISION",
    "DOMAINS",
    "PROACTIVE_VIDEO_QA_METRIC",
    "ProactiveVideoQAMedia",
    "ProactiveVideoQATask",
    "parse_answer_state",
]
