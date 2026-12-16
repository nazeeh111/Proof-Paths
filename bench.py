"""Run each index in a fresh interpreter. Preserve all answers and timing observations."""
import gc
import json
import platform
import re
import resource
import sqlite3
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as clock

from paths import engine, REL
from prepare import triples

GRAPHS=['cities','air','s1000','s10000','s100000','s1000000']
MODES=['view','walk','epoch','reuse','sql','text']
OUT=Path('profiles')


def data(name):
    return json.loads(Path('data/'+('scale' if name.startswith('s') else name)+'.json').read_text())


def mask(q):
    return re.sub(r'"[^"]+"','X',q.replace('an airport','a site').replace('a city','a site'))


def plans():
    raw={a['text']:a for a in map(json.loads,(OUT/'plans.jsonl').read_text().splitlines())}
    def margin(x):
        a,b=raw[mask(x['question'])]['logits']
        return b-a
    dev=data('s1000')['questions'][:4]
    lo=max(margin(x) for x in dev if x['hops']==2)
    hi=min(margin(x) for x in dev if x['hops']==3)
    threshold=(lo+hi)/2
    return {q:(2+(x['token']=='B'),2+(x['logits'][1]-x['logits'][0]>threshold))
            for q,x in raw.items()},threshold


def parse(text,table,index=1):
    return re.search(r'"([^"]+)"',text).group(1), REL[:table[mask(text)][index]]


def rows(name):
    return ((i,*t) for i,t in enumerate(triples(name),1))


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)


def run(name,mode):
    d=data(name)
    table,threshold=plans()
    start=clock()
    obj=engine(rows(name),mode)
    build=clock()-start
    count=len(obj.live) if hasattr(obj,'live') else obj.db.execute('SELECT count(*) FROM facts').fetchone()[0]
    result=dict(name=name,method=mode,count=count,index_ns=build,index_peak=rss(),
                cpu=platform.machine(),system=platform.system(),python=platform.python_version(),
                sqlite=sqlite3.sqlite_version,threshold=threshold,observations=[],failures=[])
    events=d['events']
    if mode=='text':
        # Select the smallest k maximizing full-path recovery at v0 on dev only.
        scores={}
        for k in (1,2,4,8,16,32,64):
            obj.k=k
            scores[k]=sum(len(obj.ask(parse(q['question'],table))[1]) for q in d['questions'][:4])
        result['dev']=scores
        obj.k=result['k']=max(scores,key=scores.get)
    for e in events:
        q=d['questions'][e['id']]
        edit=None
        if e['phase']!='initial':
            t=clock()
            obj.edit(e['remove'],e['add'])
            edit=clock()-t
        t=clock()
        plan=parse(q['question'],table)
        parsed=clock()-t
        assert plan==(q['anchor'],REL[:q['hops']]), 'calibrated plan diverges from oracle'
        times=[]
        for _ in range(6):
            t=clock()
            response=obj.ask(plan)
            times.append(clock()-t)
            if len(times)==1:
                version,found=response
            else:
                assert response==(version,found)
        assert version==e['version']
        result['observations'].append(dict(id=q['id'],phase=e['phase'],version=version,
              paths=found,answer=found[0][0] if found else None,edit_ns=edit,parse_ns=parsed,access_ns=times))
    result['peak']=rss()
    # Rebuild the final graph (including reassertions with fresh evidence IDs).
    retired={i for e in events for i in e['remove']}
    def final():
        for row in rows(name):
            if row[0] not in retired:
                yield row
        for e in events:
            for row in e['add']:
                if row[0] not in retired:
                    yield row
    answers=[obj.ask(parse(q['question'],table))[1] for q in d['questions']]
    del obj
    gc.collect()
    t=clock()
    rebuilt=engine(final(),mode,result.get('k',8))
    result['rebuild_ns']=clock()-t
    for q,answer in zip(d['questions'],answers):
        if rebuilt.ask(parse(q['question'],table))[1]!=answer:
            result['failures'].append(q['id'])
    result['rebuild_peak']=rss()
    path=OUT/f'{name}-{mode}.json'
    path.write_text(json.dumps(result,separators=(',',':'))+'\n')
    print(name,mode,count,'built',build/1e9,'rerun',result['rebuild_ns']/1e9,'peak',rss(),flush=True)


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[2] in MODES:
        run(*sys.argv[1:])
    else:
        for i,g in enumerate(sys.argv[1:] or GRAPHS):
            for m in MODES[i:]+MODES[:i]:
                subprocess.run([sys.executable,__file__,g,m],check=True)
