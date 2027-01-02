"""Check the thread and event order in an Nsight Systems trace."""
import sqlite3
import sys


with sqlite3.connect(sys.argv[1]) as db:
    events = db.execute(
        "SELECT text, start, end, globalTid FROM NVTX_EVENTS ORDER BY start, end DESC"
    ).fetchall()

if [event[0] for event in events] != ["outer", "inner", "λ", "next", "done-3"]:
    raise SystemExit(f"Unexpected NVTX events {events}")
if len({event[3] for event in events}) != 1:
    raise SystemExit("The callback changed threads")

outer, inner, mark, following, done = events
if not (outer[1] <= inner[1] <= mark[1] <= inner[2] <= outer[2] <= following[1] <= following[2] <= done[1]):
    raise SystemExit(f"Unbalanced NVTX ranges {events}")
