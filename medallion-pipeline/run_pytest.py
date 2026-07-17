import os
import subprocess
import sys

project_dir = os.path.abspath('.')
python_exe = r'c:\Users\shrswami\Desktop\Class\Pilot\.venv\Scripts\python.exe'
cmd = [python_exe, '-m', 'pytest', 'tests/test_orchestrator.py', 'tests/test_reporter.py', '-q']
print('Running:', ' '.join(cmd))
result = subprocess.run(cmd, cwd=project_dir, text=True)
sys.exit(result.returncode)
