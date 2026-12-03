"""Next-step routing for the five approved B3 DEV configurations."""

from collections.abc import Collection

from src.utils.ssl_vlm_u_selection import DEV_CONFIGS


FALLBACK = (2, 4, 5, 3)
PRIORITIES = {
    "harm": (2, 5),
    "visual_reliance": (4, 5),
    "coverage": (3,),
    "benefit": (4, 2, 5, 3),
}


def next_dev_step(
    attempted: Collection[int],
    current: int | None,
    findings: Collection[str],
    *,
    can_retry: bool = False,
    can_extend: bool = False,
    budget_remaining: bool = True,
    all_configurations_excluded: bool = False,
) -> tuple[str, int | None]:
    """Route already validated findings. No score calculation or authority to open GATE."""
    if not set(attempted) <= DEV_CONFIGS.keys() or current not in (*DEV_CONFIGS, None):
        raise ValueError("Expected a history of approved DEV configurations")
    if "integrity_failure" in findings:
        return "STOP", None
    if "qualified" in findings:
        if current is None or len(findings) != 1:
            raise ValueError("Qualification requires one configuration and no unmet criteria")
        return "NOMINATE", current
    if not budget_remaining:
        return "HOLD", None
    if "technical_failure" in findings:
        return ("RETRY", current) if can_retry and current is not None else ("HOLD", None)
    if "insufficient_support" in findings:
        if can_extend and current is not None:
            return "EXTEND_DEV", current
        if "coverage" not in findings:
            return "HOLD", None
    if not attempted and current is None:
        return "TRY", 1
    for reason, sequence in PRIORITIES.items():
        if reason in findings:
            for config in (*sequence, *FALLBACK):
                if config not in attempted and config != current:
                    return "TRY", config
            break
    observed = set(attempted) | {current}
    if all_configurations_excluded and DEV_CONFIGS.keys() <= observed:
        return "STOP", None
    return "HOLD", None
