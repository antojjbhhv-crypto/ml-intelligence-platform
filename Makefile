.PHONY: install data train test lint api dashboard mlflow docker-up docker-down

install:
	python -m pip install -r requirements-dev.txt
	python -m pip install -e . --no-deps

data:
	python scripts/generate_data.py

train:
	python scripts/train_models.py

test:
	pytest

lint:
	ruff check src scripts tests

api:
	uvicorn mlplatform.api.main:app --reload --port 8000

dashboard:
	streamlit run src/mlplatform/dashboard/app.py

mlflow:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000

docker-up:
	docker compose up --build

docker-down:
	docker compose down
