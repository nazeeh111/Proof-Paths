"""Paired comparisons and paper tables. All latency fields use microseconds."""
import csv
import json
import random
from pathlib import Path
from statistics import median
from score import write, pct


def trace(name):
    return [json.loads(x) for x in Path('profiles/'+name+'.jsonl').read_text().splitlines()]


def intervals():
    rows=trace('crossover')
    out=[]
    rng=random.Random(928)
    for shared in [True,False]:
        for reads in sorted({r['reads'] for r in rows}):
            part=[r for r in rows if r['shared']==shared and r['reads']==reads]
            series={m:{r['step']:r['wall_ns'] for r in part if r['method']==m}
                    for m in ['walk','view','epoch']}
            for base in ['walk','epoch']:
                diff=[(series[base][i]-series['view'][i])/1e3 for i in range(3,63)]
                boot=sorted(median(rng.choices(diff,k=len(diff))) for _ in range(2000))
                out.append(dict(shared=shared,reads=reads,baseline=base,n=len(diff),
                         view_wins=sum(x>0 for x in diff),paired_median_gain_us=median(diff),
                         low=boot[49],high=boot[1949]))
    write('sensitivity',out)


def figure():
    data=list(csv.DictReader(open('results/crossover.csv')))
    lines=[r'\setlength{\unitlength}{1pt}',r'\begin{picture}(400,129)']
    peak=max(float(r[m+'_wall_us']) for r in data[:6] for m in ['walk','view','epoch'])
    step=max(1, int((peak+19.999)//20)*5)
    scale=86/(step*4)
    for i in range(0,step*5,step):
        h=15+i*scale
        lines.append(r'\put(23,%.1f){\makebox(0,0)[r]{\scriptsize %s}}'%(h,i))
        lines.append(r'\put(28,%.1f){\color[gray]{0.82}\rule{365pt}{0.3pt}}'%h)
    for k,(name,c) in enumerate([('Walk','0.16'),('Maintained','0.48'),('Epoch cache','0.74')]):
        x=55+110*k
        lines.append(r'\put(%s,114){\color[gray]{%s}\rule{9pt}{7pt}}'%(x,c))
        lines.append(r'\put(%s,114){\small %s}'%(x+13,name))
    for i,r in enumerate(data[:6]):
        x=45+61*i
        lines.append(r'\put(%s,4){\makebox(0,0){\scriptsize %s}}'%(x+13,r['reads']))
        for j,(m,gray) in enumerate([('walk',.16),('view',.48),('epoch',.74)]):
            height=float(r[m+'_wall_us'])*scale
            if height>89:
                raise ValueError('Update chart axis for this machine')
            lines.append(r'\put(%s,15){\color[gray]{%s}\rule{8pt}{%.2fpt}}'%(x+10*j,gray,height))
    lines.append(r'\end{picture}')
    Path('paper/cost.tex').write_text('\n'.join(lines)+'\n')


def reader():
    cases=list(csv.DictReader(open('results/reader.csv')))
    labels={m:[int(x['ok']) for x in cases if x['mode']==m] for m in ['closed','evidence']}
    print('reader [closed, evidence] paired')
    print({(a,b):list(zip(*labels.values())).count((a,b)) for a in range(2) for b in range(2)})
    for name in ['plans','paraphrases','reader']:
        rows=trace(name)
        print(name,'ttft us',pct([x['ttft_ns'] for x in rows]),'peak MiB',max(x['peak_bytes'] for x in rows)/2**20)
    print('reader first choice count',sum(x['token']=='A' for x in trace('reader')))
    print('paraphrases',[(x['expected'],x['raw'],x['calibrated']) for x in trace('paraphrases')])


if __name__=='__main__':
    intervals()
    figure()
    if Path('results/reader.csv').exists():
        reader()
