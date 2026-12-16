# Tiny brain

A from-scratch tiny AI in NumPy, trained on the phone in Termux. It is separate from the Field Brain app (which stays private).

- `tiny-mark.py`: the current prototype. Three cells (Adam, Eve, Keeper) and a pointing eye. The runner knows no thing-words. The hands look the word up in a bank of shelves on storage and lay the card down. New in tiny-mark: before the runner reads a question, the hands mark every word that has a shelf as `#`.
- `tiny-grow-runner.py`: lets a trained tiny-mark runner grow up without starting over. It logs the questions it misses, you label them once (`teach`), and the next dose adds one silent new cell plus any new words, then trains only those while replaying the old jobs. Needs `tiny-mark.py` beside it and a trained `tiny-mark-brain-N.npz`.
- `LOG.md`: the running log of what was tried and what it showed.

## First run on the phone (Termux)

```
pkg install python python-numpy git
git clone https://github.com/meenos-svg/tiny-brain
cd tiny-brain
python tiny-mark.py 12 1     # start 1, about 12 minutes, then a report
```

Then `python tiny-mark.py 12 2` and `python tiny-mark.py 12 3` for starts 2 and 3. Every run carries on from the last. `python tiny-mark.py 0 1` gives the report for start 1 with no training. `python tiny-mark.py chat` lets you talk to it. `python tiny-mark.py words` lists how it can be asked.

## Growing it (after tiny-mark is trained)

```
python tiny-grow-runner.py chat 1      # ask it things; misses are logged ("wrong" logs the last answer)
python tiny-grow-runner.py teach       # say which card each miss wanted, e.g. height
python tiny-grow-runner.py add joist height 9 feet
python tiny-grow-runner.py 12 1        # a 12-minute dose: grows, then trains, then reports
```

Your tiny-mark brain is copied, never changed. The grown one is `tiny-grow-runner-brain-N.npz`.

To get a newer version later: `git pull` inside `tiny-brain`.

It saves `tiny-mark-brain-N.npz`, `tiny-mark-report.txt` and the `tiny-mark-bank/` folder next to the script. Git ignores them, so they stay on the phone.
