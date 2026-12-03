"""Read and validate final-training FIFO evidence for B2.

Reading a snapshot does not authorize its use for Q_pseudo.
"""

import hashlib
import json
import math
from pathlib import Path


def load_b2_final_training_fifo(snapshot_path):
    path = Path(snapshot_path)

    if not path.is_file():
        raise FileNotFoundError(path)

    raw = path.read_bytes()
    payload = json.loads(raw)

    if not isinstance(payload, dict):
        raise ValueError("B2_FIFO_INVALID_DOCUMENT")

    if payload.get("schema_version") != "1.0.0":
        raise ValueError("B2_FIFO_INVALID_SCHEMA")

    if payload.get("artifact_role") != "FINAL_TRAINING_FIFO_EVIDENCE":
        raise ValueError("B2_FIFO_INVALID_ARTIFACT_ROLE")

    if payload.get("qpseudo_evaluation_protocol_authorized") is not False:
        raise ValueError("B2_FIFO_INVALID_AUTHORIZATION_METADATA")

    if (
        type(payload.get("training_seed")) is not int
        or type(payload.get("logical_iterations_completed")) is not int
        or payload["logical_iterations_completed"] < 0
    ):
        raise ValueError("B2_FIFO_INVALID_TRAINING_IDENTITY")

    state = payload.get("fifo_state")

    if not isinstance(state, dict):
        raise ValueError("B2_FIFO_INVALID_STATE")

    if state.get("number_of_classes") != 14:
        raise ValueError("B2_FIFO_INVALID_CLASS_COUNT")

    if state.get("maximum_scores_per_class") != 256:
        raise ValueError("B2_FIFO_INVALID_CAPACITY")

    scores = state.get("scores_by_class")

    if not isinstance(scores, dict):
        raise ValueError("B2_FIFO_INVALID_CLASS_HISTORY")

    expected_keys = {str(i) for i in range(14)}

    if set(scores) != expected_keys:
        raise ValueError("B2_FIFO_MISSING_OR_EXTRA_CLASSES")

    committed_history = {}

    for class_id in range(14):
        values = scores[str(class_id)]

        if not isinstance(values, list) or len(values) > 256:
            raise ValueError("B2_FIFO_INVALID_CLASS_VALUES")

        checked = []

        for value in values:
            if type(value) not in (int, float):
                raise ValueError("B2_FIFO_INVALID_SCORE_TYPE")

            score = float(value)

            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError("B2_FIFO_INVALID_SCORE_VALUE")

            checked.append(score)

        committed_history[class_id] = checked

    return {
        "committed_history": committed_history,
        "training_seed": payload["training_seed"],
        "logical_iterations_completed": payload[
            "logical_iterations_completed"
        ],
        "snapshot_sha256": hashlib.sha256(raw).hexdigest(),
        "artifact_role": payload["artifact_role"],
        "qpseudo_evaluation_protocol_authorized": False,
    }
