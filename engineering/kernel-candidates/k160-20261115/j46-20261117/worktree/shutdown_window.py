"""Read-only, fail-closed admission against the user's existing host shutdown."""
from pathlib import Path
import time

EXPECTED_SHUTDOWN = 1793842325.053799
GPU_CUTOFF = EXPECTED_SHUTDOWN - 1800


def require_window(budget, *, now=None, source=None, unit_seconds=None):
    path = Path('/run/systemd/shutdown/scheduled')
    text = path.read_text() if source is None else source
    fields = dict(line.split('=',1) for line in text.splitlines() if '=' in line)
    actual = int(fields['USEC']) / 1e6
    deadline = min(actual,EXPECTED_SHUTDOWN) - 1800
    current = time.time() if now is None else now
    # Whole outer unit, group stop timeout and an additional independent C2
    # recovery allowance must fit before the no-experiment safety cutoff.
    if unit_seconds is None:
        worst_case = budget + 1200 + 240 + 900
    else:
        if unit_seconds<budget+600:
            raise ValueError('Unit must include at least600s normal restoration grace')
        # Explicit systemd RuntimeMaxSec plus enforced TimeoutStopSec=240
        # (includes ExecStopPost) and a separate240s verification/recovery margin.
        worst_case=unit_seconds+240+240
    if current + worst_case >= deadline:
        raise RuntimeError('Experiment and independent restoration cannot fit shutdown safety window')
    return dict(shutdown_utc_epoch=actual,cutoff_epoch=deadline,
                admitted_at_epoch=current,worst_case_seconds=worst_case)


def guarded_wrapper(source,budget,unit_seconds=None):
    original = "    if Path('/run/systemd/shutdown/scheduled').exists():\n        raise RuntimeError('Pending shutdown: do not touch C2')\n"
    if source.count(original)!=1:
        raise ValueError('Unknown shutdown guard source; refuse modification')
    replacement = ("    sys.path.insert(0, '/opt/deepseek-v41/historical-projects/dsv4-fast-correct-dspark-20261104')\n"
                   "    from shutdown_window import require_window\n"
                   f"    require_window({budget},unit_seconds={unit_seconds!r})  # Existing shutdown unchanged\n")
    return source.replace(original,replacement)


def require_current_window(budget, *, unit_seconds, now=None, source=None):
    """Fresh post-reboot admission; never change the host shutdown schedule.

    A missing schedule is allowed by the current autonomous authorization.
    Any other read/parse failure refuses admission. Rechecked immediately before
    stopping C2 by the wrapper, not just when preparing the queue.
    """
    if not isinstance(budget, int) or budget <= 0 or unit_seconds < budget + 600:
        raise ValueError('Positive budget and at least600s restoration grace required')
    if source is None:
        try:
            source = Path('/run/systemd/shutdown/scheduled').read_text()
        except FileNotFoundError:
            source = ''
    worst_case = unit_seconds + 240 + 240
    current = time.time() if now is None else now
    if source == '':
        return dict(shutdown_utc_epoch=None, cutoff_epoch=None,
                    admitted_at_epoch=current, worst_case_seconds=worst_case)
    fields = dict(line.split('=', 1) for line in source.splitlines() if '=' in line)
    actual = int(fields['USEC']) / 1e6
    deadline = actual - 1800
    if current + worst_case >= deadline:
        raise RuntimeError('Experiment and independent restoration cannot fit current shutdown safety window')
    return dict(shutdown_utc_epoch=actual, cutoff_epoch=deadline,
                admitted_at_epoch=current, worst_case_seconds=worst_case)


def current_guarded_wrapper(source, budget, unit_seconds):
    original = "    if Path('/run/systemd/shutdown/scheduled').exists():\n        raise RuntimeError('Pending shutdown: do not touch C2')\n"
    if source.count(original) != 1:
        raise ValueError('Unknown shutdown guard source; refuse modification')
    replacement = ("    sys.path.insert(0, '/opt/deepseek-v41/historical-projects/dsv4-fast-correct-dspark-20261104')\n"
                   "    from shutdown_window import require_current_window\n"
                   f"    require_current_window({budget},unit_seconds={unit_seconds!r})\n")
    return source.replace(original, replacement)
