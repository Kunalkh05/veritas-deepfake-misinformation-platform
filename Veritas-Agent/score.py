"""Local benchmark integrity and scoring checks. No network or model dependencies."""
import sys, json, hashlib, math
from pathlib import Path
from collections import Counter
LABELS = dict(image="camera synthetic", video="authentic manipulated", audio="bona_fide spoof",
              news="supported refuted insufficient_evidence conflicting_evidence")
SEEDS=(17,43,89)
def require(ok,why):
    if not ok: raise ValueError(why)
def load(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def index(rows):
    result={}
    for r in rows:
        k=r['id']
        require(isinstance(k,str) and k.strip() and k not in result,'duplicate or missing ID')
        result[k]=r
    require(result,'empty file')
    return result
def freeze(d):
    m=d/'manifest.jsonl'
    items=index(load(m))
    seen={}
    for k,r in items.items():
        t=r['task']
        require(t in LABELS and r['label'] in LABELS[t].split(),f'unknown task or label {k}')
        require(r['split'] in ('train','dev','calibration','test','external'),'unknown split')
        require(r['source'].strip() and r['rights'].strip() and r['kind']=='real_benchmark','source, rights or kind')
        require(isinstance(r['groups'],list) and r['groups'],'missing group IDs')
        require(len(r['sha256'])==64 and all(c in '0123456789abcdef' for c in r['sha256']),'bad sha256')
        for g in r['groups']+['hash:'+r['sha256']]:
            require(isinstance(g,str) and g.strip() and seen.setdefault(g,r['split'])==r['split'],'cross-split overlap: '+str(g))
    return items
def lock(d):
    freeze(d)
    values={name:digest(d/name) for name in ('manifest.jsonl','protocol.json')}
    require(isinstance(json.loads((d/'protocol.json').read_text()),dict),'protocol required')
    with (d/'lock.json').open('x') as f:json.dump(values,f)
def check(d):
    locks=json.loads((d/'lock.json').read_text())
    for name in ('manifest.jsonl','protocol.json'):
        require(digest(d/name)==locks[name],'changed '+name)
    return freeze(d)
def metrics(gold,pred,labels):
    n=len(gold); hits=sum(gold[k]['label']==pred[k]['prediction'] for k in gold)
    ns=Counter(x['label'] for x in gold.values())
    f1=[]; recall={}; conf={}
    for c in labels:
        a=ns[c]; b=sum(p['prediction']==c for p in pred.values())
        row=Counter(pred[k]['prediction'] for k,v in gold.items() if v['label']==c)
        conf[c]=dict(row)
        recall[c]=row[c]/a if a else None
        if a: f1.append(2*row[c]/(a+b))
    p=hits/n; z=1.96; q=1+z*z/n
    mid=(p+z*z/(2*n))/q; margin=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/q
    return dict(n=n,correct=hits,accuracy=p,macro_f1=sum(f1)/len(labels) if len(f1)==len(labels) else None,
        class_counts=dict(ns),recall=recall,confusion=conf,wilson95_descriptive=[mid-margin,mid+margin],
        coverage=sum(r['prediction'] in labels for r in pred.values())/n)
def score(d):
    items=check(d); output={}
    for t,names in LABELS.items():
        labels=names.split()
        gold={k:r for k,r in items.items() if r['task']==t and r['split']=='test'}
        runs=[];problems=[]
        if not gold:
            output[t]=dict(status='BLOCKED',reason='no test data');continue
        for seed in SEEDS:
            p=d/f'{t}-{seed}.jsonl'
            if not p.exists():
                problems.append(f'missing {p.name}');continue
            pred=index(load(p))
            require(pred.keys()==gold.keys(),f'{t}: extra or missing predictions')
            for k,r in pred.items():
                require(r['seed']==seed and r['prediction'] in labels+['abstain','error'],f'{t}: invalid seed or prediction')
                require(r['model_id'].strip() and r['input_sha256']==gold[k]['sha256'],'missing model or input mismatch')
                if t=='news' and r['prediction'] in ('supported','refuted','conflicting_evidence'):
                    require(isinstance(r.get('evidence_ids'),list) and any(str(v).strip() for v in r['evidence_ids']),'missing evidence IDs')
            runs.append(dict(seed=seed,**metrics(gold,pred,labels)))
        if len(gold)<100 or any(sum(r['label']==c for r in gold.values())<10 for c in labels):
            problems.append('pilot only: require 100 test items and 10 per class for this screening rule')
        status='INCOMPLETE' if problems else ('MET' if all(10*r['correct']>=9*r['n'] for r in runs) else 'BELOW_TARGET')
        output[t]=dict(status=status,reasons=problems,runs=runs)
    return dict(all_four_met=all(x['status']=='MET' for x in output.values()),tasks=output)
if __name__=='__main__':
    try:
        action,folder=sys.argv[1:];d=Path(folder)
        if action=='lock':lock(d);print('Split and protocol locked')
        elif action=='score':
            res=score(d);print(json.dumps(res,indent=2));sys.exit(0 if res['all_four_met'] else 2)
        else:raise ValueError('use lock or score')
    except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
        print('INVALID:',exc,file=sys.stderr);sys.exit(1)
