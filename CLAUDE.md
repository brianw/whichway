* NEVER catch exceptions, ALWAYS allow errors to propagate
* NEVER use fallbacks or defaults, ALWAYS `os.environ['EXPECTED_KEY']` and NEVER `os.environ.get('EXPECTED_KEY', 'some-default')`
* NEVER write comments or docstrings, the code MUST explain itself

Use `uv` for dependency management.
