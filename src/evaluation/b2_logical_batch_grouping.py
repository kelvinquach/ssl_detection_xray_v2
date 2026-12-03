"""Group B2 offline image candidates without choosing evaluation policy.

The caller supplies group_size and the ordered image records.
No Teacher inference, FIFO mutation, or checkpoint operation occurs here.
"""

from collections.abc import Mapping, Sequence


def group_b2_validation_images(
    *,
    images: Sequence[Mapping],
    group_size: int,
) -> list[dict]:
    """Group consecutive images while preserving empty-candidate images."""

    if type(group_size) is not int or group_size < 1:
        raise ValueError("B2_INVALID_LOGICAL_GROUP_SIZE")

    if not isinstance(images, (list, tuple)):
        raise TypeError("B2_IMAGES_MUST_BE_SEQUENCE")

    seen_ids = set()
    normalized = []

    for image in images:
        if not isinstance(image, Mapping):
            raise TypeError("B2_INVALID_IMAGE_RECORD")

        image_id = image.get("image_id")
        candidates = image.get("candidates")

        if type(image_id) is not int:
            raise ValueError("B2_INVALID_IMAGE_ID")

        if image_id in seen_ids:
            raise ValueError("B2_DUPLICATE_IMAGE_ID")

        if not isinstance(candidates, (list, tuple)):
            raise TypeError("B2_INVALID_IMAGE_CANDIDATES")

        seen_ids.add(image_id)

        copied_candidates = []

        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                raise TypeError("B2_INVALID_CANDIDATE")

            if candidate.get("image_id") != image_id:
                raise ValueError("B2_CANDIDATE_IMAGE_ID_MISMATCH")

            copied_candidates.append(dict(candidate))

        normalized.append({
            "image_id": image_id,
            "candidates": copied_candidates,
        })

    groups = []

    for start in range(0, len(normalized), group_size):
        group_images = normalized[start:start + group_size]

        groups.append({
            "logical_batch_id": len(groups),
            "image_ids": [
                image["image_id"]
                for image in group_images
            ],
            "image_count": len(group_images),
            "candidate_records": [
                candidate
                for image in group_images
                for candidate in image["candidates"]
            ],
        })

    return groups
