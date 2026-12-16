"""Recompute version-specific metrics without trusting a serving method's labels."""
import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

import verify
from bench import GRAPHS, MODES, plans, mask
from crossover import summarize
from verify import canon


def evaluate(answer,paths,gold):
    a=canon(answer)
    expected=set(gold)
    got={(canon(x),tuple(p)) for x,p in paths}
    correct=a in {x for x,_ in gold} if gold else a is None
    proof=bool(paths and canon(paths[0][0])==a and (a,tuple(paths[0][1])) in expected)
    any_valid=any(x==a for x,_ in expected & got)
    return int(correct),int(proof),int(any_valid),int(got==expected),int(bool(got-expected))


def pct(arr):
    return [round(median(arr)/1000,4),round(sorted(arr)[math.ceil(.95*len(arr))-1]/1000,4)]


def write(path,rows):
    with open('results/'+path+'.csv','w') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def labels(g):
    table,_=plans()
    golden=[]
    for q,e,gold,edges,derive in verify.truth(g):
        assert len(gold)=={'initial':2,'irrelevant':2,'alternate':1,'replace':1,'last':0,'restore':2}[e['phase']]
        uncal=derive(table[mask(q['question'])][0])
        golden.append(dict(id=q['id'],phase=e['phase'],version=e['version'],gold=gold,raw=uncal))
    return golden


def measure(g,m,truth):
    p=json.loads(Path(f'profiles/{g}-{m}.json').read_text())
    assert p['name']==g and p['method']==m
    assert p['count']==({'air':95488,'cities':38705}.get(g) or int(g[1:]))
    paired=[]
    for y,x in zip(truth,p['observations'],strict=True):
        assert all(y[k]==x[k] for k in ['id','phase','version'])
        if x['id']<4:
            continue
        a=canon(x['answer'])
        gold=y['gold']
        targets={v for v,_ in gold}
        if x['phase']=='initial':
            history=set()
            prev=None
            prev_targets=None
        ok,proof,any_valid,full,bad=evaluate(a,x['paths'],gold)
        paired.append(dict(graph=g,method=m,id=x['id'],version=x['version'],phase=x['phase'],
          correct=ok,proof=proof,any_valid=any_valid,complete=full,invalid_proof=bad,
          stale=int(a is not None and a in history-targets),
          flip=int(targets==prev_targets and a!=prev),
          raw_oracle_ok=evaluate(y['raw'][0][0] if y['raw'] else None,y['raw'],gold)[0]))
        history.update(targets)
        prev,prev_targets=a,targets
    t=[x for x in p['observations'] if x['id']>=4]
    summary=dict(graph=g,method=m,facts=p['count'],n=len(t),k=p.get('k',''))
    for field in ('correct','proof','any_valid','complete','invalid_proof','stale','flip','raw_oracle_ok'):
        summary[field]=sum(r[field] for r in paired)
    summary['survive']=sum(r['proof'] for r in paired if r['phase']=='alternate')
    summary['abstain_ok']=sum(r['correct'] for r in paired if r['phase']=='last')
    for key,arr in [('cold',[x['access_ns'][0] for x in t if x['phase']=='initial']),
                    ('post',[x['access_ns'][0] for x in t if x['phase']!='initial']),
                    ('warm',[v for x in t for v in x['access_ns'][1:]]),
                    ('parse',[x['parse_ns'] for x in t]),
                    ('edit',[x['edit_ns'] for x in t if x['edit_ns'] is not None]),
                    ('visible',[x['edit_ns']+x['access_ns'][0] for x in t if x['edit_ns'] is not None]),
                    ('request',[x['parse_ns']+x['access_ns'][0] for x in t])]:
        summary[key+'_median_us'],summary[key+'_p95_us']=pct(arr)
    summary.update(build_s=round(p['index_ns']/1e9,4),rebuild_s=round(p['rebuild_ns']/1e9,4),
                   peak_MiB=round(p['peak']/2**20,2),rebuild_peak_MiB=round(p['rebuild_peak']/2**20,2),
                   failed_rebuild_checks=len(p['failures']))
    return summary,paired


def reader_results():
    from reader import cases
    logs=[json.loads(x) for x in Path('profiles/reader.jsonl').read_text().splitlines()]
    cache={x['prompt']:x for x in logs}
    assert len(cache)==len(logs)
    rs=[]
    for i in [4,5,6,7]:
        for g in ['air','cities','scale']:
            for case in cases(g,i):
                row=cache[case.pop('prompt')]
                answer=(case['choices']+[None])['ABC'.index(row['token'])]
                rs.append(dict(**case,answer=answer,ok=int(canon(answer)==case['gold']),
                               token=row['token'],trace=logs.index(row)+1))
    write('reader',rs)
    print('unique prompts',len(logs),'peak MiB',max(x['peak_bytes'] for x in logs)/2**20)
    for mode in ['evidence','closed']:
        part=[r for r in rs if r['mode']==mode]
        ids={r['trace']-1 for r in part}
        print(mode,sum(x['ok'] for x in part),len(part),'TTFT us',pct([logs[i]['ttft_ns'] for i in ids]))


if __name__=='__main__':
    if not __debug__:
        sys.exit('Scoring requires Python assertions.')
    summary,paired=[],[]
    for g in sys.argv[1:] or GRAPHS:
        gold=labels(g)
        if g.startswith('s'):
            if g=='s1000':
                scale=gold
            elif 'scale' in globals():
                assert gold==scale
        Path('results/'+g+'-truth.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in gold))
        for m in MODES:
            row,events=measure(g,m,gold)
            paired.extend(events)
            summary.append(row)
            print(g,m,row['correct'],row['proof'],row['stale'],row['post_median_us'],row['edit_median_us'])
    write('summary',summary)
    write('paired',paired)
    write('crossover',[dict(zip('shared reads walk_wall_us view_wall_us epoch_wall_us walk_cpu_us view_cpu_us epoch_cpu_us'.split(),r))
                       for r in summarize(list(map(json.loads,Path('profiles/crossover.jsonl').read_text().splitlines())))])
    if len(sys.argv)==1:
        reader_results()
