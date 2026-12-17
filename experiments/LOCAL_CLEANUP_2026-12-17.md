# Local workspace cleanup, 2026-12-17

Bookkeeping for disk space freed in the cluster workspace (`/scratch/ralbe/chess_nnue`, which is not part of this repo).
Nothing in this repo was changed. The deleted data was downloaded or derived and can be rebuilt with the scripts in
`cluster/` and `training/bullet/`. Sizes are on-disk sizes (ZFS, compressed); total freed ≈ 281 GiB.

## Deleted

| path (relative to `chess_nnue/`) | size | what it was | how to rebuild |
|---|---|---|---|
| `exp2/data/lc0/` | 107.2 GiB | Leela test80-2024 monthly binpacks `bp/01-jan..06-jun`, `test80-2024-06-jun-*.binpack.zst`, `lc0.bin`, `lc0s.bin`, `sample_s1.bin` | `training/bullet/dl_months.sh`, `cluster/dl_lc0.sh` (huggingface `linrock/test80-2024`), then `cluster/extract_lc0.sh` / `cluster/sub_lc0.sh` |
| `exp2/data/evaldb/` | 28.8 GiB | `lichess_db_eval.jsonl.zst` + extracted `edb.*` | download Lichess eval DB, `cluster/extract_edb.sh` |
| `exp2/data/lichess_2026-07.pgn.zst` | 27.1 GiB | Lichess standard-games dump, July 2026 | database.lichess.org |
| `exp2/data/jul/` | 9.4 GiB | positions extracted from the July PGN (`sf.bin`, `noeval.bin`, `noeval_teacher.i16`, `sf.bin.hard*`, `sf.bin.phase`) | `cluster/extract.sh` (+ teacher labelling in `training/`) |
| `exp2/data/open/` | 6.8 GiB | opening positions from the July PGN (`sfo.bin`) | `cluster/extract_open.sh` |
| `exp2/data/syzygy/` | 0.9 GiB | Syzygy 3-5 man tablebases | any Syzygy mirror |
| `exp2/data/heldout/` | 0.5 GiB | held-out test80 July 2024 part | huggingface `linrock/test80-2024` |
| `exp2/lc0book/dl/` | 8.9 GiB | downloaded Leela self-play / TCEC games for the lc0 book experiment | `exp2/lc0book/dl_selfplay.sh` |
| `exp2/bullet/bullet/` | 0.25 GiB | clone of github.com/jw1912/bullet (+ `target-cuda/` build); our trainer is in `training/bullet/examples_quirky/` | `git clone https://github.com/jw1912/bullet` and add the `quirky` example (`Cargo.toml` `[[example]] name="quirky"`) |
| `exp2/lc0conv/nnue-pytorch/` | 0.01 GiB | clone of official-stockfish/nnue-pytorch | `git clone` |
| `exp2/bullet/ckpt/*/<run>-<SB>/`, `ckpt/smoke-1/` | 64.0 GiB | bullet checkpoints (raw + quantised + optimiser state) of the 11 Round H runs | retrain; final nets are kept (below) |
| `Native NNUE Chess/training/runs/` | 27.4 GiB | training runs of the pre-Quirky2000 "Native NNUE Chess" engine | retrain with `Native NNUE Chess/training/train_v2.py` |

## Kept locally

- `exp2/nets/` (all 156 nets, 12 GiB), including the exported final net of every bullet run in `exp2/nets/h/`.
- `exp2/data/selfplay/` (own engine self-play, 0.6 GiB) and `exp2/data/book_jul2200.bin`, `book_test.bin`.
- `exp2/bullet/logs/` (full training logs), `exp2/bullet/ckpt/<run>/quirky.bin`, `exp2/bullet/RUNS.md` (the table below).
- All scripts, ledger, SPSA state, `exp2/src`, `exp2/runs`, `exp2/lc0book/out`, `bench/`, `heads/`, `sweep/`,
  and the rest of `Native NNUE Chess/` (source, UI, tests, `data/positions.bin`).

## Bullet training runs (Round H): results in a nutshell

Checkpoints (`ckpt/<run>/<run>-<SB>/{raw,quantised}.bin` + optimiser state, 64 GiB) were deleted on 2026-12-17.
Kept: full training logs in `logs/<run>.out`, exported nets in `../nets/h/*.nnue`, `ckpt/<run>/quirky.bin`.
Elo results: see `../ledger/LEDGER.md` Round H (pilots row, wave 2, Hn_* rows).

| run | config | data (Leela test80 2024 binpacks) | schedule | loss SB10 | final loss (SB) | train time | GPU |
|---|---|---|---|---|---|---|---|
| p1_base | threats=true dual=true scale=0.39 L1=1024 L2=32 L3=32 | 01-jan,02-feb | sb=1..40 lr 0.001->0.0000024300007 warmup 500 wdl 0.2->0.4 | 0.007646 | 0.01429 (40) | 1h 38m 3s | NVIDIA RTX A4000 |
| p2_nothr | threats=false dual=true scale=0.39 L1=1024 L2=32 L3=32 | 01-jan,02-feb | sb=1..40 lr 0.001->0.0000024300007 warmup 500 wdl 0.2->0.4 | 0.008217 | 0.01473 (40) | 1h 44m 10s | Quadro RTX 5000 |
| p3_wdl00 | threats=true dual=true scale=0.39 L1=1024 L2=32 L3=32 | 01-jan,02-feb | sb=1..40 lr 0.001->0.0000024300007 warmup 500 wdl 0->0.2 | 0.003414 | 0.00600 (40) | 2h 55m 43s | Quadro RTX 5000 |
| p4_wdl46 | threats=true dual=true scale=0.39 L1=1024 L2=32 L3=32 | 01-jan,02-feb | sb=1..40 lr 0.001->0.0000024300007 warmup 500 wdl 0.4->0.6 | 0.01683 | 0.02776 (40) | 0h 45m 13s | NVIDIA GeForce RTX 4070 Ti SUPER |
| p5_lr2 | threats=true dual=true scale=0.39 L1=1024 L2=32 L3=32 | 01-jan,02-feb | sb=1..40 lr 0.002->0.0000024300007 warmup 500 wdl 0.2->0.4 | 0.00798 | 0.01449 (40) | 0h 42m 3s | NVIDIA GeForce RTX 4070 Ti SUPER |
| p6_nodual | threats=true dual=false scale=0.39 L1=1024 L2=32 L3=32 | 01-jan,02-feb | sb=1..40 lr 0.001->0.0000024300007 warmup 500 wdl 0.2->0.4 | 0.007651 | 0.01430 (40) | 1h 32m 33s | NVIDIA TITAN V |
| p7_noreg | threats=true dual=true scale=0.39 L1=1024 L2=32 L3=32 | 01-jan,02-feb | sb=1..40 lr 0.001->0.0000024300007 warmup 500 wdl 0.2->0.4 | 0.007514 | 0.01417 (40) | 1h 7m 1s | NVIDIA RTX A5000 |
| p8_seed2 | threats=true dual=true scale=0.39 L1=1024 L2=32 L3=32 | 01-jan,02-feb | sb=1..40 lr 0.001->0.0000024300007 warmup 500 wdl 0.2->0.4 | 0.00763 | 0.01428 (40) | 0h 56m 44s | NVIDIA RTX A5000 |
| smoke | threats=true dual=true scale=0.39 L1=1024 L2=32 L3=32 | 01-jan | sb=1..1 lr 0.001->0.0000024300007 warmup 500 wdl 0.2->0.4 |  | 0.02695 (1) | 0h 0m 31s | - |
| w2_nothr | threats=false dual=true scale=0.39 L1=1024 L2=32 L3=32 | 01-jan,02-feb,03-mar,04-apr,05-may,06-jun | sb=1..200 lr 0.001->0.0000024300007 warmup 500 wdl 0.2->0.4 | 0.007024 | 0.01393 (200) | 8h 17m 56s | Quadro RTX 5000 |
| w2_thr | threats=true dual=true scale=0.39 L1=1024 L2=32 L3=32 | 01-jan,02-feb,03-mar,04-apr,05-may,06-jun | sb=1..200 lr 0.001->0.0000024300007 warmup 500 wdl 0.2->0.4 | 0.006474 | 0.01341 (200) | 8h 12m 36s | NVIDIA RTX A4000 |

Exported nets kept in `exp2/nets/h/`: p1-10.nnue, p1-40.nnue, p2-40.nnue, p3-40.nnue, p4-10.nnue, p4-20.nnue, p4-40.nnue, p5-20.nnue, p5-40.nnue, p6-40.nnue, p7-40.nnue, p8-40.nnue, w2_nothr-20.nnue, w2_nothr-200.nnue, w2_thr-20.nnue, w2_thr-200.nnue

Ledger summary: pilots p1-p8 (40 SB x 100M pos, Jan+Feb) all too short; p1-40 vs W512_sf: Elo -43.6 +/- 14.0 (1106 g). Threats cut loss ~7% (SB10 base 0.00765 vs nothr 0.00822); nodual = base. Wave 2 (200 SB, 20B pos, Jan-Jun): w2_thr-200 Elo +34.2 +/- 16.6 vs W512_sf -> shipped as Quirky2000 weights/L1024T_lc0.nnue; w2_nothr-200 Elo +22.3 +/- 16.4 (runner-up). Mid-training snapshot w2_nothr-20: Elo -137 (snapshots useless).
