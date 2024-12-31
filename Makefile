install:
	poetry install
	poetry run pre-commit install  # Install pre-commit hooks

requirements:
	@echo "Exporting dependencies to requirements.txt and requirements-dev.txt"
	poetry export --without-hashes --without dev -f requirements.txt > requirements.txt
	poetry export --with dev --without-hashes -f requirements.txt > requirements-dev.txt

lint:
	poetry run black . --check --exclude '.venv'
	poetry run flake8 --exclude=.venv
	
vulture-check:
	poetry run vulture .
	
format:
	poetry run black .

test:
	poetry run pytest --cov=src --ignore=tests/integration tests/

coverage:
	PYTHONPATH=src poetry run pytest --cov=src --cov-report=xml --cov-report=html --ignore=tests/integration tests/

hooks:
	poetry run pre-commit run --all-files

commit-check: lint hooks test