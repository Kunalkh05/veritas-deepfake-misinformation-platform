"""One launch. Optional bounded automatic repair. No permission overrides."""
import argparse, shutil, subprocess, sys, os
from pathlib import Path
from audit import inspect, show
from papers import ROOT, DB, index, load, connect

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true',help='inspect tools and data only')
    mode.add_argument('--interactive',action='store_true',help='open CLI with assignment submitted, permit live approval dialogs')
    parser.add_argument('--model',help='optional model ID from agy models')
    parser.add_argument('--effort',choices=['high','xhigh','max'],default='high')
    parser.add_argument('--repairs',type=int,choices=[0,1,2],default=1)
    args=parser.parse_args()
    os.chdir(ROOT)
    exe=shutil.which('agy')
    if not exe: raise SystemExit('Missing agy on PATH. Install Antigravity CLI and sign in.')
    def output(flag):
        result=subprocess.run([exe,flag],text=True,capture_output=True,timeout=20,check=True)
        return result.stdout+result.stderr
    print('Antigravity',output('--version').strip())
    help_text=output('--help')
    for flag in ('--sandbox','--mode','--effort','--print-timeout','--prompt-interactive','--print'):
        if flag not in help_text: raise SystemExit('CLI lacks '+flag)
    print(len(load()),'research records')
    if not DB.exists() and (ROOT.parent/'Deepfake-65-Papers/References.csv').exists() and shutil.which('pdftotext'):
        index(ROOT.parent)
    if DB.exists():
        with connect() as conn:
            stats=conn.execute("select count(distinct id),count(*) from pages where id like 'S%'").fetchone()
            if stats!=(65,1023): raise SystemExit("Incomplete local index. Rebuild with papers.py index.")
            print('Indexed locally:',stats[0],'PDFs,',stats[1],'pages.')
    else: print('Screening notes only. Original paper index unavailable.')
    if (ROOT/'product').is_symlink(): raise SystemExit('Refusing symlink product/.')
    brief=(ROOT/'Veritas-Build.md').read_text()
    flags=[exe,'--sandbox','--mode','auto','--effort',args.effort]
    if args.model: flags+=['--model',args.model]
    if args.check:
        print("Launch configuration:",' '.join(flags[1:]),'| No AI request sent.')
        return 0
    initial='Execute Veritas-Build.md completely now. Read that file, contract.json and the provided research in this directory. Write only inside product/. Continue until verified or genuinely blocked. No separate planning turn.'
    if args.interactive:
        os.execv(exe,flags+['--prompt-interactive',initial])
    state=ROOT/'.local'
    state.mkdir(exist_ok=True,mode=0o700)
    for attempt in range(1+args.repairs):
        statusfile=ROOT/'product/reports/run.json'
        before=statusfile.stat().st_mtime_ns if statusfile.is_file() else None
        print('Requesting implementation.' if not attempt else 'Requesting corrective work on the same build.',flush=True)
        prompt=brief if not attempt else initial+' The preceding invocation finished with incomplete structural checks. Reinspect product/, run python3 audit.py and repair all actionable failures. Preserve verified work. Do not erase evidence or conceal missing results.'
        result=subprocess.run(flags+['--print-timeout','0','--print',prompt])
        if result.returncode:
            print('CLI exited without success. Check login, permissions, effort support and quota. Existing files retained.')
            return result.returncode
        errors,blocked=inspect()
        if before is not None and statusfile.is_file() and before==statusfile.stat().st_mtime_ns:
            errors.append("Stale report. No newly written run.json.")
        code=show(errors,blocked)
        if not errors or not (ROOT/'product').is_dir() or not any((ROOT/'product').iterdir()): return code
    return code

if __name__=='__main__':
    if sys.version_info < (3,11): raise SystemExit("Use Python 3.11 or newer.")
    sys.exit(main())
