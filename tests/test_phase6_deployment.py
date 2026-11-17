import pytest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_project_file(name):
    path = ROOT / name
    assert path.is_file(), f"Missing deployment file: {name}"
    return path.read_text(encoding="utf-8-sig")


@pytest.mark.skip(reason="Docker is not used in this project demonstration.")
def test_dockerfile_uses_python_314_and_installs_requirements():
    content = read_project_file("Dockerfile")
    assert "FROM python:3.14-slim" in content
    assert "pip install --no-cache-dir -r requirements.txt" in content


@pytest.mark.skip(reason="Docker is not used in this project demonstration.")
def test_dockerfile_runs_as_non_root_user():
    content = read_project_file("Dockerfile")
    assert "useradd" in content
    assert "USER appuser" in content


@pytest.mark.skip(reason="Docker is not used in this project demonstration.")
def test_dockerfile_exposes_streamlit_and_has_healthcheck():
    content = read_project_file("Dockerfile")
    assert "EXPOSE 8501" in content
    assert "/_stcore/health" in content
    assert '"dashboard.py"' in content


@pytest.mark.skip(reason="Docker is not used in this project demonstration.")
def test_compose_has_persistent_data_volumes():
    content = read_project_file("docker-compose.yml")
    assert "model_pulse_data:/app/data" in content
    assert "model_pulse_experiments:/app/experiments" in content
    assert "restart: unless-stopped" in content


@pytest.mark.skip(reason="Docker is not used in this project demonstration.")
def test_dockerignore_excludes_local_environments_and_secrets():
    content = read_project_file(".dockerignore")
    assert ".venv/" in content
    assert "backups/" in content
    assert ".env" in content
    assert "data/" in content


def test_deployment_documentation_explains_persistence_and_startup():
    content = read_project_file("docs/deployment.md")
    assert "docker compose up --build -d" in content
    assert "docker compose down -v" in content
    assert "model_pulse_data" in content
