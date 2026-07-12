from datetime import datetime


def generate_run_name(prefix: str = "CATB_Run") -> str:
    """
    Generate a unique MLflow run name with timestamp.

    Format:
    <PREFIX>_YYYY-MM-DD_HHhMMmSSsfffms

    Example:
    XGB_run_2025-12-20_16h42m18s042ms

    Millisecond precision avoids collisions when several runs are started
    within the same second (e.g. re-running notebook cells back to back).
    """
    if not prefix or not prefix.strip():
        raise ValueError("Le préfixe du run MLflow ne peut pas être vide.")

    now = datetime.now()
    timestamp = now.strftime("%Y-%m-%d_%Hh%Mm%Ss")
    milliseconds = now.microsecond // 1000
    return f"{prefix}_{timestamp}{milliseconds:03d}ms"
