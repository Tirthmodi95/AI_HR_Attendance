# Security and Deployment Guide

## Important reality about GitHub source protection
If a repository is **public**, anyone can download full source code.
There is no way to hide only `app.py` in a public repo.

Use one of these options:
1. Keep repository **private**.
2. Deploy on your server and do not publish source publicly.
3. Publish only a limited/demo version in a public repo.

## Production checklist
1. Set environment variables from `.env.example`.
2. Change admin credentials immediately.
3. Keep `FLASK_DEBUG=0` in production.
4. Use HTTPS behind reverse proxy (Nginx/Cloudflare).
5. Keep `database/attendance.db`, `dataset/`, and secrets out of git.
6. Restrict server firewall (allow only needed ports).
7. Add regular database backups.
8. Rotate credentials periodically.

## Recommended GitHub settings
1. Private repository.
2. Branch protection on `main`.
3. Require pull request reviews.
4. Enable secret scanning and Dependabot alerts.
5. Add collaborators with least privilege.

## Extra hardening (next phase)
1. Move employee passwords from plain text to hashed passwords.
2. Add CSRF token protection on all forms.
3. Add per-route role checks (Admin/Employee) with decorators.
4. Add production WSGI server (`gunicorn`/`waitress`) with Nginx.
