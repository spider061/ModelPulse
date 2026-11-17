# Model Pulse — Docker Deployment

## Requirements

- Docker Desktop installed and running on Windows, or Docker Engine with the
  Docker Compose plugin on Linux.
- The project source code and `requirements.txt`.

## Start Model Pulse

Open PowerShell in the project directory:

```powershell
Copy-Item .env.example .env
docker compose up --build -d
```

Open the application:

http://localhost:8501

## Check the container

```powershell
docker compose ps
docker compose logs --tail 100 model-pulse
```

The container includes a health check using Streamlit's `/_stcore/health`
endpoint. Allow a short startup period before expecting it to report healthy.

## Stop and restart

Stop the application without deleting stored data:

```powershell
docker compose down
```

Start it again:

```powershell
docker compose up -d
```

## Persistent storage

Docker Compose creates two named volumes:

- `model_pulse_data` stores the SQLite database, uploaded data and model files.
- `model_pulse_experiments` stores experiment data.

These volumes remain when the container is stopped or recreated.

To inspect the volumes:

```powershell
docker volume ls
```

**Important:** `docker compose down -v` deletes these volumes and their data.
Do not use it unless you intentionally want to erase the stored application data.

## Change the port

Edit `.env` and set, for example:

```text
MODEL_PULSE_PORT=8502
```

Then recreate the container:

```powershell
docker compose up -d
```

Open http://localhost:8502.

## Rebuild after code changes

```powershell
docker compose up --build -d
```

## Security and deployment notes

- The application runs as a non-root user inside the container.
- Do not put passwords, API keys or private credentials in the Dockerfile.
- Keep `.env` and Streamlit secrets out of version control.
- The default configuration is intended for local testing and controlled
  deployment. Public internet deployment still requires HTTPS, authentication,
  access controls, backups and an appropriate hosting configuration.
- The Docker image installs the dependencies listed in `requirements.txt`.
  Pin and test dependency versions before relying on reproducible production
  builds.
- The application should be tested with real uploaded datasets and registry
  artifacts after deployment.
