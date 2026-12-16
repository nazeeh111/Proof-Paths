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
        for mode in ('sql','walk','text','epoch','view'):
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
