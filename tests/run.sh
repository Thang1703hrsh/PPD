#!/usr/bin/env bash
# All tests, each file in its own process. They need no GPU.
cd "$(dirname "$0")/.."
CUDA_HOME=$(PYTHONPATH=trainer python -c "import cuda_home, os; print(os.environ.get('CUDA_HOME', ''))")
export CUDA_HOME
status=0
for file in test_ppd test_runner test_equivalence test_families test_plugin; do
  echo "== $file"
  python -m unittest "tests.$file" > "/tmp/ppd_$file.log" 2>&1 || status=1
  tail -n 3 "/tmp/ppd_$file.log"
  grep -E "^(ERROR|FAIL)" "/tmp/ppd_$file.log"
done
exit $status
