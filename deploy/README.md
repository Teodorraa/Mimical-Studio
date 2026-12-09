# Publish the web app

The production Compose file serves the Expo web app and Django API at one HTTPS hostname. The backend stores accounts and progress in the accounts volume. The local development database is excluded from the build.

1. Copy the project, including its model files, to a Docker Compose host. Point the hostname's DNS records to the host and allow incoming TCP traffic on ports 80 and 443.
2. Copy `deploy/.env.example` to `deploy/.env` and restrict its permissions with `chmod 600 deploy/.env`. Enter the public hostname, without a scheme, and a private Django secret generated with `python3 -c "import secrets; print(secrets.token_urlsafe(64))"`. Enter your SMTP provider's host, STARTTLS port, username, credential and verified sender.
3. From the project root run `docker compose --env-file deploy/.env -f compose.production.yaml up -d --build`.
4. On a fresh database, run `docker compose --env-file deploy/.env -f compose.production.yaml exec backend python manage.py seed` once to load the lessons.
5. Open the public HTTPS address on a phone. Register using a mailbox you control, confirm the code, allow camera access and complete an exercise. Sign in again to check that progress was saved.

Back up the accounts volume regularly. Compose keeps the named volumes across ordinary restarts. Removing volumes erases the stored database and certificates.
