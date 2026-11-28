# 1/3 blend bot (Alpaca paper trading)

QQQ only, three sleeves netted into one position:
- 1/3 buy & hold QQQ (held overnight)
- 1/3 ensemble of 80 opening-range-breakout variants (flat by the close)
- 1/3 noise-area intraday momentum (flat by the close)

## Setup (GitHub Actions)
1. Create a NEW Alpaca paper account just for this bot (Alpaca dashboard, account menu, open a new paper account). The bot assumes it owns the account's whole QQQ position.
2. Create a new **public** GitHub repo and upload everything in this folder, including `.github/workflows/blend-bot.yml`.
   (Public = free Actions minutes. A trading day uses ~420 minutes, more than the 2,000/month a private repo gets free.)
3. Repo, Settings, Secrets and variables, Actions: add `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` (the new paper keys).
4. Actions tab: enable workflows, then "Run workflow" once to test. Logs land in `logs/YYYY-MM-DD.csv`.

## Controls
- Stop intraday trading: add a file named `STOP` to the repo (the QQQ hold sleeve is untouched).
- Stop everything: disable the workflow in the Actions tab, then close the position in Alpaca.
- Safety rails: gross position capped at 3.5x equity; intraday sleeves stop for the day if the account is down 5%.

## Run locally instead
    pip install -r requirements.txt
    export APCA_API_KEY_ID=... APCA_API_SECRET_KEY=...
    python blend_bot.py --dry-run     # decisions only, no orders
    python blend_bot.py               # trade today
