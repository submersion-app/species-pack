# Cloud model benchmark history

One row per full benchmark run (`benchmark.py run` without `--limit`), on
the held-out underwater test photos, for photos of every species. Generated
from `history.jsonl`; do not edit by hand.

## Series: test set c50f6664782c, prompt 1, grading 1

| Date | Model | On-device pack | Answered | Top-1 on-device | Top-1 cloud | Extra right (second opinion) | $/photo (list) | $ per extra right |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-08 | claude:claude-fable-5-2:effort=high | 2026.11.20.0513 | 1075/1075 | 65% (62%-68%) | 75% (72%-78%) | 179 | $0.0239 | $0.118 |
| 2026-12-08 | claude:claude-fable-5-2:effort=max | 2026.11.20.0513 | 1075/1075 | 65% (62%-68%) | 78% (75%-80%) | 198 | $0.1122 | $0.530 |
| 2026-12-08 | claude:claude-fable-5-2:effort=medium | 2026.11.20.0513 | 1075/1075 | 65% (62%-68%) | 65% (62%-68%) | 111 | $0.0127 | $0.098 |
| 2026-12-08 | claude:claude-haiku-5-5:effort=high | 2026.11.20.0513 | 1075/1075 | 65% (62%-68%) | 25% (22%-28%) | 4 | $0.0004 | $0.086 |
| 2026-12-08 | claude:claude-haiku-5-5:effort=max | 2026.11.20.0513 | 1075/1075 | 65% (62%-68%) | 27% (24%-30%) | 0 | $0.0050 | n/a |
| 2026-12-08 | claude:claude-haiku-5-5:effort=medium | 2026.11.20.0513 | 1075/1075 | 65% (62%-68%) | 27% (24%-30%) | 3 | $0.0003 | $0.097 |
| 2026-12-08 | claude:claude-opus-5-5:effort=high | 2026.11.20.0513 | 1075/1075 | 65% (62%-68%) | 65% (62%-68%) | 100 | $0.0129 | $0.111 |
| 2026-12-08 | claude:claude-opus-5-5:effort=max | 2026.11.20.0513 | 1075/1075 | 65% (62%-68%) | 68% (65%-70%) | 116 | $0.1700 | $1.338 |
| 2026-12-08 | claude:claude-opus-5-5:effort=medium | 2026.11.20.0513 | 1075/1075 | 65% (62%-68%) | 64% (61%-67%) | 115 | $0.0118 | $0.088 |
| 2026-12-08 | claude:claude-sonnet-5-5:effort=high | 2026.11.20.0513 | 1075/1075 | 65% (62%-68%) | 51% (48%-54%) | 53 | $0.0058 | $0.094 |
| 2026-12-08 | claude:claude-sonnet-5-5:effort=max | 2026.11.20.0513 | 1075/1075 | 65% (62%-68%) | 54% (51%-57%) | 60 | $0.0633 | $0.931 |
| 2026-12-08 | claude:claude-sonnet-5-5:effort=medium | 2026.11.20.0513 | 1075/1075 | 65% (62%-68%) | 45% (42%-48%) | 40 | $0.0032 | $0.065 |
