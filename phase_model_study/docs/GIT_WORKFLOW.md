# Git workflow

Two people push to the same `main` branch, so we follow three rules.

1. **Each person stays in their own folder.** Kartikey works in `phase_model_study/`. Devika works at the repo root and in `comparison/`. Nobody edits the other's files. If you need something from the other side, copy it into your folder and note in the file header where it came from (the files in `phase_model_study/core/` do this).
2. **Pull before you start, and pull again before you push.**
3. **Never force-push.**

## Every work session

```bash
cd ~/research/WiDeFus
git pull --rebase origin main      # get the other person's work first
# ... work ...
git add phase_model_study           # add only your own folder, never "git add ."
git commit -m "short description of what changed"
bash phase_model_study/sync_and_push.sh
```

`sync_and_push.sh` refuses to push if you have uncommitted changes, or if your commits touch anything outside `phase_model_study/`. It pulls with rebase, checks again, then pushes.

## If a pull reports a conflict

This should not happen while we stay in separate folders. If it does:

```bash
git status                          # shows the conflicting files
git rebase --abort                  # go back to how things were before the pull
```

Then talk to each other before changing anything.

## Large files

Do not commit `.mat` recordings, `.npz` window files or anything over about 50 MB. GitHub rejects files over 100 MB. Share them through Drive and write the link in the relevant README.
