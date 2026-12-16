import io
import json
import random
import unittest
from contextlib import redirect_stdout
from paths import Graph, REL, engine, walk
from proof import replay
from verify import verify


class TestGraph(unittest.TestCase):
    def test_general_prefixes(self):
        rng=random.Random(7921)
        db=Graph([])
        live={}
        plans=[(node,rels) for node in 'abc' for rels in [('r',)*3,('r','s','r'),('s','r')]]
        for i in range(1,161):
            for plan in plans:
                gold=walk(lambda s,r: [(k,v) for k,(u,p,v) in live.items() if s==u and p==r],plan)
                self.assertEqual(db.ask(plan),(i-1,gold))
            remove=rng.sample(list(live),min(len(live),rng.randrange(3) if len(live)<14 else 2))
            for j in remove:
                del live[j]
            triple=rng.choice('abc'),rng.choice('rs'),rng.choice('abc')
            live[i]=triple
            db.edit(remove,[(i,*triple)])

    def test_non_reusable_identity(self):
        g=Graph([(1,'a','r','a')])
        q='a',('r','r')
        self.assertEqual(g.ask(q),(0,(('a',(1,1)),)))
        g.edit([1],[])
        self.assertEqual(g.ask(q),(1,()))
        with self.assertRaises(ValueError):
            g.edit([],[(1,'a','r','b')])
        with self.assertRaises(ValueError):
            g.edit([],[(2,'a','r','b'),(2,'b','r','a')])
        self.assertEqual(g.version,1)

    def test_projection(self):
        for mode in ('sql','walk','text','filter','epoch','view'):
            g=engine([(1,'a','member','b'),(2,'a','member','c')],mode)
            q='a',REL[:2]
            self.assertFalse(g.ask(q)[1])
            g.edit([],[(3,'c','country','d'),(4,'b','country','d')])
            self.assertEqual(g.ask(q),(1,(('d',(1,4)),('d',(2,3)))))
            g.edit([4],[])
            self.assertEqual(g.ask(q),(2,(('d',(2,3)),)))
            g.edit([3],[])
            self.assertFalse(g.ask(q)[1])

    def test_tamper(self):
        rows=list(replay('s1000',4))
        def check():
            with redirect_stdout(io.StringIO()):
                verify(map(json.dumps,rows))
        check()
        rows[2]['proof']=rows[1]['proof']
        with self.assertRaises(AssertionError):
            check()

    def test_accept_surviving_alternate_and_alias(self):
        from score import evaluate
        from verify import canon
        rows=list(replay('air',5))
        for key in ['proof','facts']:
            rows[1][key]=rows[2][key]
        rows[1]['answer']='Europe'
        rows[2]['alternate_after_loss']=False
        with redirect_stdout(io.StringIO()):
            verify(map(json.dumps,rows))
        self.assertEqual(canon('Slovenia'),'kSI')
        self.assertEqual(canon('sI'),'kSI')
        self.assertEqual(evaluate('Europe',[('zEU',(1,)),('zEU',(2,))],[('zEU',(2,))]),
                         (1,0,1,0,1))

    def test_alias_coverage(self):
        from pathlib import Path
        from verify import truth
        names=json.loads(Path('data/aliases.json').read_text())
        for name in ['air','cities']:
            for q,e,gold,_,_ in truth(name):
                for target,_ in gold:
                    self.assertIn(target,names)
