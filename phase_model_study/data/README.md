# data

OPERAnet `.mat` recordings go here. They are not committed because each one is several GB. Everything in this folder except this file is ignored by git.

Get them with the fetch tool (turn any VPN off first):

```bash
cd phase_model_study
python -m tools.fetch_operanet --list        # what is in the archive
python -m tools.fetch_operanet 2 3 56        # the three recordings used so far
```

If the files are already on disk somewhere else, link them instead of copying:

```bash
ln -s ~/research/data/operanet/wificsi1_exp002.mat data/
```

The scripts take file paths as arguments, so any location works.

| Recording | Room | Person | Used in |
|---|---|---|---|
| wificsi1_exp002.mat | 1 | One | Exp 4, 5, 5b |
| wificsi1_exp003.mat | 1 | One | Exp 4, 5, 5b |
| wificsi1_exp056.mat | 2 | One | Exp 4, 5, 5b |

Source: OPERAnet (Bocus et al., Scientific Data, 2022), figshare collection 5551209, licence CC0.

## Held-out recordings (Round 2 final only)

Person Five (exp033, room 1; exp061, room 2) and person Seven (exp057, room 2) are kept for the final numbers. Downloading them is fine; nothing reads them until the final run. When Round 2's development run is decided:

```bash
python -m tools.fetch_operanet 33 57 61
python -m tools.export_operanet_windows data/wificsi1_exp0{18,29,30,31,32,33,56,57,58,59,60,61}.mat \
    data/wificsi1_exp0{01,19,55}.mat --out ~/research/data/operanet_windows --include-heldout
```

The export marks their windows `heldout_final` (Five) and `heldout_extra` (Seven). Every development tool reads only `dev` windows, and the classifier refuses to run a development score if held-out windows reach it. Only `benchmark/round2_real.py --final` (or `benchmark/classifier.py --heldout`) scores them.

