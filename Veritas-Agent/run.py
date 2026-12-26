"""Launch the coordinator from a Veritas root. Does not override CLI permissions."""
import sys,shutil,subprocess
from pathlib import Path
root=Path.cwd()
kit=Path(__file__).resolve().parent
if len(sys.argv)>1 and sys.argv[1]=='--check':
    sys.exit(subprocess.call([sys.executable,'-B',str(kit/'test_score.py')]))
if not (root/'product/veritas/engine.py').is_file():
    sys.exit('Run from the Veritas root containing product/veritas/engine.py.')
agy=shutil.which('agy')
if not agy: sys.exit('agy unavailable. Open this project in Antigravity and submit the README prompt.')
if not kit.is_relative_to(root):sys.exit('Place the unpacked Veritas-Agent folder inside the Veritas root.')
subprocess.run([sys.executable,'-B',str(kit/'test_score.py')],check=True)
prompt=f'Your immutable kit directory is {kit.relative_to(root)}. Read BENCHMARK.md there.\n'+(kit/'AGENT.md').read_text()
f=root/'product/reports/local90/FINAL.md'
original=f.stat().st_mtime_ns if f.is_file() else None
for i in range(4):
    print(f'Coordinator session {i+1}/4. Training budgets persist across sessions.',flush=True)
    r=subprocess.run([agy,'-p',prompt])
    if r.returncode:sys.exit('Antigravity exited with an error. Inspect its message. Use README interactive fallback if review is required.')
    if f.is_file() and f.stat().st_size>0 and f.stat().st_mtime_ns!=original:
        print('Handoff:',f);break
    prompt='Resume the same assignment from STATE.md. Never retest a revealed holdout. Finish pending work or document blockers.\n'+prompt
else:sys.exit('No final report after four sessions. Inspect product/reports/local90/STATE.md. No result claimed.')
