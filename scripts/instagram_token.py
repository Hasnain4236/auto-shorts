"""Check and renew the Instagram token in .env, then copy it to GitHub.

    .venv\\Scripts\\python scripts\\instagram_token.py Hasnain4236/auto-shorts

1. Confirms IG_ACCESS_TOKEN works and shows which Instagram account it posts to.
2. Renews it for another 60 days (Instagram allows this once a token is a day old) and
   writes the new token, IG_USER_ID and IG_TOKEN_SET (today's date) into .env.
3. Runs push_secrets.py so GitHub Actions gets them.
Re-run it every ~50 days; the daily learning report on Telegram reminds you.
Token values are never printed.
"""
from __future__ import annotations

import subprocess
import sys
from datetime import date
from pathlib import Path

from dotenv import dotenv_values, set_key

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import instagram  # noqa: E402


def main() -> int:
    env_file = ROOT / ".env"
    token = (dotenv_values(env_file).get("IG_ACCESS_TOKEN") or "").strip()
    if not token:
        print("IG_ACCESS_TOKEN is empty in .env. Paste the token from the Meta app dashboard first.")
        return 2
    try:
        me = instagram.account(token)
    except instagram.InstagramError as e:
        print(f"The token doesn't work yet: {e}")
        return 1
    print(f"Token works: @{me['username']} (Instagram user id {me['id']})")
    if instagram.host(token) == instagram.GRAPH:
        try:
            new = instagram.refresh_token(token)
            token = new["access_token"]
            print(f"Renewed: valid for {int(new.get('expires_in', 0)) // 86400} more days")
        except instagram.InstagramError as e:
            print(f"Not renewed ({e}); a brand-new token can only be renewed after 24 hours. Using it as is.")
    else:
        print("Facebook-type token: it lasts about 60 days; make a new one in the Meta dashboard when reminded.")
    set_key(str(env_file), "IG_ACCESS_TOKEN", token, quote_mode="never")
    set_key(str(env_file), "IG_USER_ID", me["id"], quote_mode="never")
    set_key(str(env_file), "IG_TOKEN_SET", date.today().isoformat(), quote_mode="never")
    if len(sys.argv) > 1:
        return subprocess.call([sys.executable, str(ROOT / "scripts" / "push_secrets.py"), sys.argv[1]])
    print("Saved to .env. Run scripts/push_secrets.py <owner/repo> to copy it to GitHub.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
