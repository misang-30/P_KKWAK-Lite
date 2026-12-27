import csv,json
from pathlib import Path

def summarize(base):
    rows=[]
    for p in sorted(base.glob('*/evaluation.json')):
        d=json.loads(p.read_text());row={k:d[k] for k in ('variant','mode','steps','seed','parameters')};row['mode_equivalent']=d['variant'] in 'BFG'
        for k,s in d['suites'].items():
            n=s['trials'];o=s['outcomes'];row.update({f'{k}_protocol':s.get('protocol','legacy_single_suite_v1'),f'{k}_trials':n,f'{k}_goal_pct':100*o.get('goal',0)/n,f'{k}_center_pass_pct':100*s['center']['center_passes']/n,f'{k}_fall':o.get('fall',0),f'{k}_map_violation':o.get('map_violation',0),f'{k}_p95_mm':s['center']['goal_center_error_mm'].get('p95')})
        rows.append(row)
    (base/'comparison.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    if rows:
        with (base/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        print('Completed comparisons:',len(rows),flush=True)
