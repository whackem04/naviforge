.PHONY: check test test-serial
check:
	bash tools/check.sh

test:
	python3 tools/run_tests.py

test-serial:
	python3 tools/run_tests.py --serial
