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
