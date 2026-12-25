# Security

## Reporting a problem

Please report security issues privately through GitHub's **"Report a vulnerability"** button
(Security tab), not as a public issue. I'll respond as soon as I can.

## What this project protects, and how

The project downloads public sports data, builds predictions, and publishes a static web page.
It has no user accounts, no server, no database and no secrets. The realistic risks are
untrusted data, the software supply chain, and the automation that runs on a schedule.

| Risk | Where | Control | Verified by |
|---|---|---|---|
| Malicious text in downloaded data runs in the browser (XSS) | Dashboard | Every value is escaped before it is inserted into the page; numbers pass through `float()` | `tests/test_web.py::test_hostile_names_render_as_text` |
| Data breaks out of the embedded `<script>` | Dashboard | JSON is embedded with every `<` escaped as `\u003c` | `test_embedded_data_cannot_break_out_of_script` |
| Injected or third-party script runs on the public site | GitHub Pages | Content-Security-Policy: `default-src 'none'`, scripts only by SHA-256 hash, `connect-src 'none'`, `form-action 'none'`, `base-uri 'none'`, `no-referrer` | `test_public_site_has_strict_csp`, headless browser check |
| Spreadsheet formula injection (CSV injection) | `data/*.csv` you may open in Excel | `safety.safe_frame` prefixes `= + - @` text with `'` | `tests/test_safety.py` |
| Tampered, wrong or partial downloads | `fetch_data.py` | HTTPS only; host allowlist checked on every redirect; 400 MB cap; must look like CSV; retries; atomic replace keeps the last good file | `test_downloader_refuses_unapproved_urls` |
| Unsafe parsing | Data loading | Only CSV is read (no pickle, eval, YAML or R data files) | `bandit` |
| Bad command-line input stored in files | `players.py` | Dates must be ISO `YYYY-MM-DD`; notes are stripped of control characters and capped at 200 chars; teams/players must match known names | `tests/test_safety.py` |
| Vulnerable dependency | Python packages | Exact versions pinned; `pip-audit` in CI; Dependabot weekly | CI |
| Compromised GitHub Action | Workflows | Only official `actions/*`, pinned to full commit SHAs; Dependabot updates them | `zizmor --persona=pedantic` |
| Over-privileged automation | Workflows | `permissions: {}` by default; per-job least privilege; `persist-credentials: false`; token only in the single push step; no `pull_request_target` | `zizmor`, `actionlint` |
| Leaked secrets | Repository | None are used; `.gitignore` blocks `.env`, keys and certificates | review |

## Privacy

The data is public sports information (team results, player statistics, official injury reports).
The dashboard stores nothing about visitors. Its only external requests are to Google Fonts for typography.

## Checking it yourself

```bash
pip install -r requirements-dev.txt
ruff check .
bandit -q -r . -x ./tests,./data,./web,./site
pip-audit -r requirements.txt
python export_web.py && pytest -q
pip install zizmor actionlint-py && zizmor --persona=pedantic .github/workflows/ && actionlint
```
