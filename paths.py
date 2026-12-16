"""Single-writer path queries. A view watches every reachable prefix, even misses."""
from collections import defaultdict
import sqlite3

REL = ('member','country','continent')


def validate(live, retired, remove, add):
    ids = [i for i,_,_,_ in add]
    if (len(set(remove))!=len(remove) or not all(i in live for i in remove)
            or len(set(ids))!=len(ids) or any(i in live or i in retired for i in ids)):
        raise ValueError('unknown deletion or non-fresh assertion ID')


def walk(lookup, plan):
    frontier = [(plan[0], ())]
    for relation in plan[1]:
        frontier = [(v, prefix+(eid,)) for u,prefix in frontier
                    for eid,v in lookup(u,relation)]
    return tuple(sorted(frontier))


class Graph:
    """Methods share the same adjacency representation and response contract."""
    def __init__(self, rows, mode='view'):
        self.mode, self.version = mode, 0
        self.live, self.retired, self.adj = {}, set(), {}
        self.watch = defaultdict(set)
        self.found, self.ready = {}, {}
        self.dirty = set()
        for i,u,r,v in rows:
            self.live[i] = u,r,v
            self.adj.setdefault((u,r),{})[i] = v

    def _prefix(self, q, ids, node, insert):
        depth = len(ids)
        if depth == len(q[1]):
            paths = self.found[q]
            if insert:
                paths.add((node, ids))
            else:
                paths.remove((node, ids))
            self.dirty.add(q)
            return
        key = node,q[1][depth]
        if insert:
            self.watch[key].add((q,ids))
        else:
            self.watch[key].remove((q,ids))
            if not self.watch[key]:
                del self.watch[key]
        for i,v in self.adj.get(key,{}).items():
            self._prefix(q, ids+(i,), v, insert)

    def _change(self, i,u,r,v,insert):
        key = u,r
        if insert:
            self.live[i] = u,r,v
            self.adj.setdefault(key,{})[i] = v
        # Process pre-existing prefixes once. Paths with repeated occurrences
        # of this edge are extended at their first occurrence only.
        for q,ids in tuple(self.watch.get(key,())):
            if i not in ids:
                self._prefix(q,ids+(i,),v,insert)
        if not insert:
            del self.live[i]
            self.retired.add(i)
            del self.adj[key][i]
            if not self.adj[key]:
                del self.adj[key]

    def _publish(self):
        for q in self.dirty:
            self.ready[q] = tuple(sorted(self.found[q]))
        self.dirty.clear()

    def edit(self, remove, add):
        validate(self.live,self.retired,remove,add)
        if self.mode=='epoch':
            self.ready.clear()
        for i in remove:
            self._change(i,*self.live[i],False)
        for row in add:
            self._change(*row,True)
        self._publish()
        self.version+=1

    def ask(self, q):
        if self.mode=='walk':
            paths = walk(self._lookup,q)
        elif q in self.ready:
            paths = self.ready[q]
        elif self.mode=='view':
            self.found[q]=set()
            self.dirty.add(q)
            self._prefix(q,(),q[0],True)
            self._publish()
            paths=self.ready[q]
        elif self.mode in ('epoch','reuse'):
            paths=self.ready[q]=walk(self._lookup,q)
        else:
            raise ValueError(self.mode)
        return self.version,paths

    def _lookup(self,u,r):
        return self.adj.get((u,r),{}).items()


class Database:
    def __init__(self, rows, mode='sql', k=8):
        self.db = db = sqlite3.connect(':memory:')
        self.mode, self.k, self.version = mode,k,0
        self.retired=set()
        if mode in ('text','filter'):
            db.execute('CREATE VIRTUAL TABLE facts USING fts5(s,r,t)')
        else:
            db.execute('CREATE TABLE facts(id INTEGER PRIMARY KEY,s TEXT,r TEXT,t TEXT)')
        with db:
            db.executemany('INSERT INTO facts(rowid,s,r,t) VALUES(?,?,?,?)',rows)
            if mode=='sql':
                db.execute('CREATE INDEX hops ON facts(s,r,t)')

    def __contains__(self,i):
        return self.db.execute('SELECT 1 FROM facts WHERE rowid=?',(i,)).fetchone() is not None

    def edit(self,remove,add):
        validate(self,self.retired,remove,add)
        with self.db:
            self.db.executemany('DELETE FROM facts WHERE rowid=?',((x,) for x in remove))
            self.db.executemany('INSERT INTO facts(rowid,s,r,t) VALUES(?,?,?,?)',add)
        self.retired.update(remove)
        self.version+=1

    def _search(self,u,r):
        if self.mode=='filter':
            expr='s:"'+u.replace('"','""')+'"'
            return list(self.db.execute('SELECT rowid,t FROM facts WHERE facts MATCH ? AND s=? AND r=? '
                                        'ORDER BY rank,rowid LIMIT ?', (expr,u,r,self.k)))
        # Quoted field-specific BM25; exact check after punctuation tokenization.
        expr = 's:"'+u.replace('"','""')+'" AND r:"'+r.replace('"','""')+'"'
        rows = self.db.execute('SELECT rowid,t,s,r FROM facts WHERE facts MATCH ? '
                               'ORDER BY rank,rowid LIMIT ?', (expr,self.k))
        return [(i,v) for i,v,s,p in rows if s==u and p==r]

    def ask(self,q):
        if self.mode in ('text','filter'):
            return self.version,walk(self._search,q)
        u,rels=q
        cols=','.join(f'f{i}.rowid' for i in range(len(rels)))
        joins=''.join(f' JOIN facts f{i} ON f{i}.s=f{i-1}.t' for i in range(1,len(rels)))
        tests=''.join(f' AND f{i}.r=?' for i in range(len(rels)))
        stmt=f'SELECT f{len(rels)-1}.t,{cols} FROM facts f0{joins} WHERE f0.s=?{tests}'
        return self.version,tuple(sorted((row[0],row[1:]) for row in self.db.execute(stmt,(u,*rels))))


def engine(rows,mode,k=8):
    if mode in ('sql','text','filter'):
        return Database(rows,mode,k)
    return Graph(rows,mode)
