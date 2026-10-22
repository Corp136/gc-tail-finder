"""
Keep Windows from idle-sleeping while a long download runs   [CODE]
===================================================================
Asks Windows (SetThreadExecutionState, the call video players use) not to idle-sleep for
as long as this script runs, and stops by itself when the watched log file contains the
finish line, or after a maximum number of hours. No setting is changed: the request
disappears when the script ends. A closed lid or a manual Sleep still sleeps.

Usage:  python stay_awake_until.py <log file> "<finish text>" [max hours, default 24]
"""
import ctypes
import sys
import time
from pathlib import Path

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def main():
    log, finish = Path(sys.argv[1]), sys.argv[2]
    hours = float(sys.argv[3]) if len(sys.argv) > 3 else 24.0
    t_end = time.time() + hours * 3600
    try:
        while time.time() < t_end:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
            if log.exists() and finish in log.read_text(encoding="utf-8", errors="ignore"):
                print(f"{time.strftime('%H:%M:%S')} finish line seen in {log.name}; letting the PC sleep again")
                break
            time.sleep(60)
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)


if __name__ == "__main__":
    main()
