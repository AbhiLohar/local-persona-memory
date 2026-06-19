# Step-by-Step: Publishing to PyPI

## Phase 5 — CI/CD (already set up in .github/workflows/ci.yml)

Push to GitHub and CI runs automatically on every push.

## Phase 6 — Publishing to PyPI

### Step 1: Create accounts
- PyPI (production): https://pypi.org/account/register/
- TestPyPI (for testing): https://test.pypi.org/account/register/

### Step 2: Create API tokens
- Go to PyPI → Account Settings → API Tokens
- Create token scoped to this project
- Save it somewhere safe — shown only once

### Step 3: Install build tools
```bash
pip install build twine
```

### Step 4: Build the package
```bash
cd local-persona-memory
python -m build
# Creates: dist/local_persona_memory-0.1.0.tar.gz
#          dist/local_persona_memory-0.1.0-py3-none-any.whl
```

### Step 5: Test on TestPyPI first (always do this)
```bash
twine upload --repository testpypi dist/*
# Enter: __token__
# Enter: your-testpypi-token

# Test install from TestPyPI
pip install --index-url https://test.pypi.org/simple/ local-persona-memory
```

### Step 6: Publish to real PyPI
```bash
twine upload dist/*
# Enter: __token__
# Enter: your-pypi-token
```

### Step 7: Verify it works
```bash
pip install local-persona-memory
python -c "from local_persona_memory import PersonaMemoryManager; print('Success!')"
```

## Releasing updates (v0.2.0)

```bash
# 1. Update version in pyproject.toml: version = "0.2.0"
# 2. Update CHANGELOG.md
# 3. Commit: git commit -m "chore: bump version to 0.2.0"
# 4. Tag: git tag v0.2.0
# 5. Push tag: git push origin v0.2.0
# CI/CD automatically builds and publishes!
```

## Automating publish via GitHub Actions (already in ci.yml)

Add your PyPI token to GitHub:
  Repository → Settings → Secrets → Actions → New secret
  Name: PYPI_API_TOKEN
  Value: your-token

Now every `git push --tags` auto-publishes to PyPI!
