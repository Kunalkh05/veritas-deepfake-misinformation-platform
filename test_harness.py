"""Offline checks of the harness only. No external agent requests or model assets."""
import contextlib, csv, io, json, os, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import audit, papers, run

class HarnessTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base=Path(temp.name).resolve()
        self.project=self.base/'product'
    def populate(self):
        report={'run_id':'fixture','started_at':'2026-01-01T00:00:00Z','finished_at':'2026-01-01T00:01:00Z'}
        for name in audit.CONTRACT["files"]:
            path=self.project/name
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_text('structural check fixture')
        for group in ('capabilities','cases'):
            report[group]={k:dict(status='passed',detail='mock-only test',evidence='reports/check.log') for k in audit.CONTRACT[group]}
        self.file=self.project/'reports/run.json'
        self.file.write_text(json.dumps(report))
        endpoints={}
        for method,urls in audit.ROUTES.items():
            for route in urls: endpoints.setdefault(route,{})[method]={}
        (self.project/'reports/openapi.json').write_text(json.dumps({'paths':endpoints}))
        (self.project/'reports/example.json').write_text(json.dumps(dict(media={},context={},claims=[],evidence=[])))
        with (self.project/'reports/research.csv').open('w') as f:
            out=csv.writer(f)
            out.writerow('id access locator decision application artifact'.split())
            for i in audit.IDS: out.writerow([i,'test','test','exclude','test','test'])
        return report
    def test_resources(self):
        self.assertEqual({r['id'] for r in papers.load()},{f'{p}{i:02d}' for p,n in [('S',65),('N',34),('X',11),('P',2)] for i in range(1,n+1)})
        self.assertEqual(sum(r.get('pages',0) for r in papers.load()),1023)
    def test_missing(self):
        self.assertTrue(audit.inspect(self.project)[0])
    def test_valid_shape(self):
        self.populate()
        self.assertEqual(audit.inspect(self.project),([],[]))
    def test_block(self):
        r=self.populate()
        r['capabilities']['image'].update(status='blocked',remedy='needs a checkpoint')
        self.file.write_text(json.dumps(r))
        self.assertEqual(audit.inspect(self.project),([],['capabilities.image']))
    def test_escape(self):
        r=self.populate()
        (self.base/'outside').write_text('outside')
        r['cases']['offline']['evidence']='../outside'
        self.file.write_text(json.dumps(r))
        self.assertTrue(audit.inspect(self.project)[0])
    def test_bad_evidence(self):
        self.populate()
        (self.project/'reports/example.json').write_text('{"media":{},"context":{},"evidence":[],"claims":[{"verdict":"refuted","evidence_ids":["bad"]}]}')
        self.assertTrue(audit.inspect(self.project)[0])
    def test_repair(self):
        for f in ['run.py','audit.py','papers.py','contract.json','Veritas-Build.md']:
            shutil.copyfile(papers.ROOT/f,self.base/f)
        shutil.copytree(papers.ROOT/'research',self.base/'research')
        mock=self.base/'agy'
        mock.write_text("""#!/bin/sh
case "$1" in
--help) echo '--sandbox --mode --effort --print --print-timeout --prompt-interactive' ;;
--version) echo 'simulated' ;;
*) mkdir -p product
echo "$1 $2 $3 $4 $5 $6 $7 $8" >> product/arguments ;;
esac
""")
        mock.chmod(0o700)
        res=subprocess.run([sys.executable,'run.py'],cwd=self.base,env={**os.environ,'PATH':str(self.base)+':/usr/bin:/bin'},text=True,capture_output=True)
        self.assertEqual(res.returncode,1,res.stderr)
        self.assertEqual((self.project/'arguments').read_text().splitlines(),['--sandbox --mode auto --effort high --print-timeout 0 --print']*2)
if __name__=="__main__": unittest.main()
