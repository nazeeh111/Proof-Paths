"""Standalone auditor. No serving, planning, preparation or scoring modules."""
import gzip
import json
import sys
from pathlib import Path


ALIASES={x.casefold():key for key,names in json.loads(Path('data/aliases.json').read_text()).items()
         for x in names+[key]}


def canon(x):
    if x is None:
        return None
    x=x.strip()
    return ALIASES.get(x.casefold(),x)


def source(name):
    if name.startswith('s'):
        for i in range(64):
            for j in range(2):
                yield (f'r{i}','member',f'p{i}_{j}')
                yield (f'p{i}_{j}','country',f'k{i}')
            yield (f'k{i}','continent',f'z{i%6}')
        for j in range(int(name[1:])-320):
            if not j%1024:
                yield (f'r{j//1024%64}','member',f'dead{j}')
            elif j%32==1:
                yield (f'r{j//32%64}','near',f'p{j%64}_0')
            else:
                yield (f'b{j//4}',('member','country','continent','near')[j%4],f'x{j}')
    else:
        with gzip.open('data/'+name+'.txt.gz','rt') as f:
            for line in f:
                yield tuple(line.split())


def truth(name):
    d=json.loads(Path('data/'+('scale' if name.startswith('s') else name)+'.json').read_text())
    roots={q['anchor'] for q in d['questions']}
    edges={j:t for j,t in enumerate(source(name),1) if t[0] in roots or t[1]=='continent'
           and not t[0].startswith('b')}
    targets={t for u,r,t in edges.values() if r=='member'}
    edges.update({j:t for j,t in enumerate(source(name),1) if t[0] in targets})
    version=0
    seen=set(edges)
    for e in d['events']:
        if e['remove'] or e['add']:
            version+=1
        assert version==e['version']
        for i in e['remove']:
            edges.pop(i)
        for i,s,p,o in e['add']:
            assert i not in seen
            edges[i]=s,p,o
            seen.add(i)
        q=d['questions'][e['id']]
        def derive(hops):
            frontier={(q['anchor'],())}
            for r in ['member','country','continent'][:hops]:
                frontier={(v,path+(j,)) for u,path in frontier
                          for j,(s,p,v) in edges.items() if s==u and r==p}
            return sorted(frontier)
        yield q,e,derive(q['hops']),edges,derive


def verify(lines):
    records=[json.loads(line) for line in lines]
    name,num=records[0]['graph'],records[0]['id']
    assert len(records)==6
    i=0
    for q,e,gold,edges,_ in truth(name):
        if q['id']!=num:
            continue
        row=records[i]
        assert (row['id'],row['graph'],row['phase'],row['version'])==(num,name,e['phase'],e['version'])
        assert row['question']==q['question']
        assert row['relations']==['member','country','continent'][:q['hops']]
        assert row['supports']==len(gold)
        witness=(canon(row['answer']),tuple(row['proof']))
        if gold:
            assert witness in gold, (witness,gold)
        else:
            assert witness==(None,())
        assert row['facts']==[[j,*edges[j]] for j in row['proof']]
        if i:
            prior=(canon(records[i-1]['answer']),tuple(records[i-1]['proof']))
            lost=bool(prior[0] and prior[0]==witness[0] and prior not in gold)
            assert row['alternate_after_loss']==lost
            if lost:
                print(f"v{records[i-1]['version']} {list(prior[1])} -> v{row['version']} {row['proof']}, same answer {witness[0]}")
        else:
            assert not row['alternate_after_loss']
        i+=1
    assert i==6
    print('All six snapshots verified, including abstention and fresh restoration IDs.')


if __name__=='__main__':
    if not __debug__:
        sys.exit('Verification requires Python assertions.')
    verify(sys.stdin)
