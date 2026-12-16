# Tiny brain

A from-scratch tiny AI in NumPy, trained on the phone in Termux. It is separate from the Field Brain app (which stays private).

- `tiny-mark.py`: the current prototype. Three cells (Adam, Eve, Keeper) and a pointing eye. The runner knows no thing-words. The hands look the word up in a bank of shelves on storage and lay the card down. New in tiny-mark: before the runner reads a question, the hands mark every word that has a shelf as `#`.
- `LOG.md`: the running log of what was tried and what it showed.

## First run on the phone (Termux)

```
pkg install python python-numpy git
git clone https://github.com/meenos-svg/tiny-brain
cd tiny-brain
python tiny-mark.py 12 1     # start 1, about 12 minutes, then a report
```

Then `python tiny-mark.py 12 2` and `python tiny-mark.py 12 3` for starts 2 and 3. Every run carries on from the last. `python tiny-mark.py 0 1` gives the report for start 1 with no training. `python tiny-mark.py chat` lets you talk to it. `python tiny-mark.py words` lists how it can be asked.

To get a newer version later: `git pull` inside `tiny-brain`.

It saves `tiny-mark-brain-N.npz`, `tiny-mark-report.txt` and the `tiny-mark-bank/` folder next to the script. Git ignores them, so they stay on the phone.
