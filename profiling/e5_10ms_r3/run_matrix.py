"""Run the 10 ms / three-round E5 protocol through the shared E5 engine."""
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e5.run_matrix import Protocol, interrupted, main as run_e5

PROTOCOL = Protocol(
    plan_schema='e5-caption-target10ms-r3-v2',
    rounds=3,
    interval_ms=10.0,
    observed_cadence=True,
)


def main(argv=None):
    """Keep this protocol selected in both the campaign and isolated worker."""
    return run_e5(argv, protocol=PROTOCOL, entrypoint=Path(__file__).resolve())


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupted)
    main()
