"""Read-only structural checks. Never execute agent-generated product code."""
from pathlib import Path
import csv, json, sys, datetime
ROOT=Path(__file__).resolve().parent
CONTRACT=json.loads((ROOT/'contract.json').read_text())
IDS={r['id'] for r in json.loads((ROOT/'research/sources.json').read_text())}
ROUTES={"get":["/health","/v1/models","/v1/jobs/{id}"],
        "post":["/v1/analyze","/v1/detect/image","/v1/detect/video","/v1/detect/audio",
                "/v1/verify/claim","/v1/verify/context"],"delete":["/v1/jobs/{id}"]}

def audit(product=ROOT/'product'):
    errors,blocked=[],[]
    if product.is_symlink() or not product.is_dir():
        return ['No regular product/ directory'],[]
    def valid(name):
        if not isinstance(name,str) or not name or Path(name).is_absolute(): return False
        path=(product/name).resolve()
        return path.is_relative_to(product.resolve()) and path.is_file() and path.stat().st_size>0
    for name in CONTRACT['files']:
        if not valid(name): errors.append("Missing or empty "+name)
    if valid("reports/research.csv"):
        with (product/'reports/research.csv').open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        found={r.get('id') for r in rows}
        if found!=IDS or len(rows)!=len(IDS):
            errors.append("Research ID mismatch or duplicates. Missing: "+', '.join(sorted(IDS-found)[:12]))
        for r in rows:
            if any(not (r.get(k) or '').strip() for k in ['id','access','locator','decision','application','artifact']) or r.get('decision') not in ['adopt','compare','caution','exclude']:
                errors.append('Invalid research entry '+str(r.get('id')))
    def read(name):
        if not valid('reports/'+name): return {}
        return json.loads((product/'reports'/name).read_text())
    if valid("reports/openapi.json"):
        paths=read('openapi.json').get('paths',{})
        for method,names in ROUTES.items():
            for name in names:
                if method not in paths.get(name,{}): errors.append("Missing endpoint "+method+' '+name)
    if valid("reports/example.json"):
        sample=read('example.json')
        for key in ['media','context','claims','evidence']:
            if key not in sample: errors.append("Missing response field "+key)
        ids={r.get('id') for r in sample.get('evidence',[]) if r.get('id')}
        if len(ids)!=len(sample.get('evidence',[])): errors.append("Duplicate or missing evidence IDs")
        for claim in sample.get('claims',[]):
            cited=set(claim.get('evidence_ids',[]))
            if not cited<=ids or (not cited and claim.get('verdict') in ['supported','refuted','conflicting_evidence']):
                errors.append("Untraceable evidence in example")
    if valid('reports/run.json'):
        report=read('run.json')
        if not report.get('run_id'): errors.append("Missing run ID")
        start,end=[datetime.datetime.fromisoformat(report[k]) for k in ('started_at','finished_at')]
        if end<start: errors.append("Invalid timestamps")
        for group in ('capabilities','cases'):
            for key in CONTRACT[group]:
                item=report.get(group,{}).get(key,{})
                label=group+'.'+key
                path=item.get("evidence")
                if not valid(path) or (product/path).resolve()==(product/'reports/run.json').resolve() or not str(item.get('detail') or '').strip():
                    errors.append(label+' lacks an evidence file or details')
                status=item.get('status')
                if status in ('blocked','failed') and not item.get('remedy'): errors.append(label+" lacks remedy")
                if status=='blocked': blocked.append(label)
                elif status!='passed': errors.append(label+' '+str(status or 'absent'))
    return errors,blocked

def inspect(product=ROOT/'product'):
    try: return audit(product)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, csv.Error,RuntimeError) as exc:
        return ['Invalid audit input: '+str(exc)[:240]],[]

def show(errors,blocked):
    for msg in errors: print('ERROR',msg)
    for msg in blocked: print('BLOCKED',msg)
    if not errors and not blocked: print('Structural checks passed. Review execution logs and measurements before relying on results.')
    return 1 if errors else (2 if blocked else 0)
if __name__=='__main__': sys.exit(show(*inspect()))
