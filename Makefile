# Target to install dependencies using Poetry 
install:
	poetry install
	poetry run pre-commit install  # Install pre-commit hooks

# Target to export dependencies to requirements.txt and requirements-dev.txt
requirements:
	@echo "Exporting dependencies to requirements.txt and requirements-dev.txt"
	poetry export --without-hashes --without dev -f requirements.txt > requirements.txt
	poetry export --with dev --without-hashes -f requirements.txt > requirements-dev.txt

# Linting with black, flake8, and vulture
lint:
	poetry run black . --check --exclude '.venv'
	poetry run flake8 --exclude=.venv
	
vulture-check:
	poetry run vulture .
	
# Automatically format code with black
format:
	poetry run black .

# Run tests with pytest and show test coverage (basic coverage output)
test:
	poetry run pytest --cov=src --ignore=tests/integration tests/

# Generate a detailed coverage report in XML and HTML formats
coverage:
	PYTHONPATH=src poetry run pytest --cov=src --cov-report=xml --cov-report=html --ignore=tests/integration tests/

# Run all pre-commit hooks across all files
hooks:
	poetry run pre-commit run --all-files

# Run linting, hooks, and tests before allowing a commit
commit-check: lint hooks test