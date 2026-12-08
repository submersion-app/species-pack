# Cloud model benchmark history

One row per full benchmark run (`benchmark.py run` without `--limit`), on
the held-out underwater test photos, for photos of every species. Generated
from `history.jsonl`; do not edit by hand.

## Series: test set c50f6664782c, prompt 1, grading 1

| Date | Model | On-device pack | Answered | Top-1 on-device | Top-1 cloud | Extra right (second opinion) | $/photo (list) | $ per extra right |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-08 | claude:claude-haiku-5-5:effort=medium | 2026.11.20.0513 | 1075/1075 | 65% (62%-68%) | 27% (24%-30%) | 3 | $0.0003 | $0.097 |
| 2026-12-08 | claude:claude-opus-5-5:effort=medium | 2026.11.20.0513 | 1075/1075 | 65% (62%-68%) | 64% (61%-67%) | 115 | $0.0118 | $0.088 |
| 2026-12-08 | claude:claude-sonnet-5-5:effort=medium | 2026.11.20.0513 | 1075/1075 | 65% (62%-68%) | 45% (42%-48%) | 40 | $0.0032 | $0.065 |
