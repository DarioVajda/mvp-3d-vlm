import os

# 4x decord's default: retries when seeking to the last frames of a video, which can time out on a busy node (a
# VSI-Bench eval failed on scannetpp/27dd4da69e.mp4, 2026-11-21). Set here so that every training and eval entry point
# has it before decord is used.
os.environ.setdefault("DECORD_EOF_RETRY_MAX", "40960")
