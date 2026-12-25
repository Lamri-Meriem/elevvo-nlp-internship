"""The console of Windows cannot print letters such as "ş" by default. This makes every command print UTF-8."""
import sys

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")
