"""Interleaved edit/read batches. A changed suffix feeds 32 registered queries."""
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns
from paths import Graph, REL


def test():
    plans=[(f'r{i}',REL) for i in range(32)]
    facts=[(i+1,p[0],'member',f'x{i}') for i,p in enumerate(plans)]
    facts.extend((i+33,f'x{i}','country','c') for i in range(32))
    methods=['walk','view','epoch']
    series=[]
    for shared in (True,False):
        for reads in [1,2,4,8,16,32,64,128]:
            objects={m:Graph(facts+[(65,'c','continent','a'),(66,'unused','continent','a')],m)
                     for m in methods}
            for obj in objects.values():
                for plan in plans:
                    obj.ask(plan)
            last=65 if shared else 66
            for i in range(63):
                seq=[plans[(j+7*i)%32] for j in range(reads)]
                node='c' if shared else 'unused'
                value='a' if i%2 else 'b'
                delta=([last],[(100+i,node,'continent',value)])
                outputs=[]
                for m in methods[i%3:]+methods[:i%3]:
                    obj=objects[m]
                    t=process_time_ns()
                    w=perf_counter_ns()
                    obj.edit(*delta)
                    result=[obj.ask(p) for p in seq]
                    wall=perf_counter_ns()-w
                    cpu=process_time_ns()-t
                    outputs.append(result)
                    if i>=3:
                        series.append(dict(shared=shared,reads=reads,step=i,method=m,
                                           cpu_ns=cpu,wall_ns=wall))
                assert outputs[0]==outputs[1]==outputs[2]
                assert all(v==i+1 and len(x)==1 and x[0][0]==(value if shared else 'a')
                           for v,x in outputs[0])
                last=100+i
    return series


def summarize(series):
    for shared in [True,False]:
        for reads in sorted({x['reads'] for x in series}):
            row=[x for x in series if x['reads']==reads and x['shared']==shared]
            yield [shared,reads]+[median(x[t] for x in row if x['method']==m)/1000
                                for t in ['wall_ns','cpu_ns'] for m in ['walk','view','epoch']]


if __name__=='__main__':
    series=test()
    Path('profiles/crossover.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in series))
    for row in summarize(series):
        print(*row)
