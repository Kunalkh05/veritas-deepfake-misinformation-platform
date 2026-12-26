import unittest,tempfile,json,hashlib
from pathlib import Path
from score import LABELS,SEEDS,lock,score
class Tests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.d=Path(t.name)
        rows=[]
        for task,classes in LABELS.items():
            labs=classes.split()
            for i in range(100):
                k=task+str(i)
                rows.append(dict(id=k,task=task,split='test',label=labs[i%len(labs)],source='unit',rights='unit',kind='real_benchmark',groups=[k],sha256=hashlib.sha256(k.encode()).hexdigest()))
            for s in SEEDS:
                self.write(f'{task}-{s}.jsonl',[dict(id=x['id'],input_sha256=x['sha256'],seed=s,model_id='test',prediction=x['label'] if i<90 else 'abstain',evidence_ids=['unit']) for i,x in enumerate(rows[-100:])])
        self.rows=rows
        self.write('manifest.jsonl',rows);(self.d/'protocol.json').write_text('{}');lock(self.d)
    def write(self,name,rows):
        (self.d/name).write_text(''.join(json.dumps(x)+'\n' for x in rows))
    def test_boundary(self):self.assertTrue(score(self.d)['all_four_met'])
    def test_one_failure(self):
        f=self.d/'audio-89.jsonl';f.write_text(f.read_text().replace('"bona_fide"','"error"',1))
        self.assertEqual(score(self.d)['tasks']['audio']['status'],'BELOW_TARGET')
    def test_missing(self):
        (self.d/'news-17.jsonl').unlink();self.assertFalse(score(self.d)['all_four_met'])
    def test_lock(self):
        (self.d/'protocol.json').write_text('{"changed":true}')
        with self.assertRaises(ValueError):score(self.d)
    def test_leak(self):
        self.rows[0].update(split='train',groups=self.rows[1]['groups']);self.write('manifest.jsonl',self.rows)
        with self.assertRaises(ValueError):lock(self.d)
    def test_omission(self):
        f=self.d/'image-17.jsonl';f.write_text(''.join(f.read_text().splitlines(True)[:-1]))
        with self.assertRaises(ValueError):score(self.d)
    def test_duplicate(self):
        f=self.d/'video-43.jsonl';f.write_text(f.read_text()*2)
        with self.assertRaises(ValueError):score(self.d)
    def test_citation(self):
        f=self.d/'news-43.jsonl';f.write_text(f.read_text().replace('["unit"]','[]'))
        with self.assertRaises(ValueError):score(self.d)
if __name__=='__main__':unittest.main()
