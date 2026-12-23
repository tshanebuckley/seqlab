"""The reference solutions of the textbook track, checked against brute force, scikit-learn and scipy.

Every check here is written from the definition of the problem, not from the reference code."""


def test_reference_solutions_against_independent_methods():
    import itertools, random, math, re, sys
    import numpy as np
    from collections import Counter
    from seqlab.algo import PROBLEMS as P, core
    from seqlab.algo import ch01,ch02,ch03,ch04,ch06,ch08,ch09,ch10,ch11
    R=random.Random(0); bad=[]; done=[]
    def ok(name,cond,info=''):
        done.append(name)
        if not cond: bad.append((name,info)); print('BAD',name,str(info)[:300])
    def dna(n): return ''.join(R.choice('ACGT') for _ in range(n))
    H=lambda a,b: sum(x!=y for x,y in zip(a,b))
    for _ in range(40):
        t=dna(R.randint(20,60)); k=R.randint(2,4); p=dna(k); d=R.randint(0,2)
        ok('BA1A',ch01.count_pattern(t,p)==len(re.findall(f'(?={p})',t)))
        ok('BA1G',ch01.hamming(t,t[::-1])==H(t,t[::-1]))
        allw=[''.join(w) for w in itertools.product('ACGT',repeat=k)]
        ok('BA1K',ch01.frequency_array(t,k)==[len(re.findall(f'(?={w})',t)) for w in allw])
        ok('BA1L',ch01.pattern_to_number(p)==allw.index(p)); ok('BA1M',ch01.number_to_pattern(allw.index(p),k)==p)
        ok('BA1N',ch01.neighbors(p,d)=={w for w in allw if H(w,p)<=d})
        ok('BA1H',ch01.approximate_matches(p,t,d)==[i for i in range(len(t)-k+1) if H(t[i:i+k],p)<=d])
        cnt={w:sum(H(t[i:i+k],w)<=d for i in range(len(t)-k+1)) for w in allw}; m=max(cnt.values())
        ok('BA1I',sorted(ch01.frequent_words_mismatches(t,k,d))==sorted(w for w in allw if cnt[w]==m))
        rc=lambda s:s[::-1].translate(str.maketrans('ACGT','TGCA')); c2={w:cnt[w]+cnt[rc(w)] for w in allw}; m=max(c2.values())
        ok('BA1J',sorted(ch01.frequent_words_both_strands(t,k,d))==sorted(w for w in allw if c2[w]==m))
        L=R.randint(8,20); tt=R.randint(2,3)
        ok('BA1E',sorted(ch01.clumps(t,k,L,tt))==sorted({w for i in range(len(t)-L+1) for w in allw if len(re.findall(f'(?={w})',t[i:i+L]))>=tt}),(t,k,L,tt))
        S=[dna(15) for _ in range(4)]; dist=lambda w:sum(min(H(w,s[i:i+k]) for i in range(len(s)-k+1)) for s in S)
        ok('BA2H',ch02.total_distance(p,S)==dist(p)); ok('BA2B',dist(ch02.median_string(k,S))==min(map(dist,allw)))
        ok('BA2A',sorted(ch02.motif_enumeration(k,min(d,1),S))==sorted(w for w in allw if all(min(H(w,s[i:i+k]) for i in range(len(s)-k+1))<=min(d,1) for s in S)))
        prof=[[R.random() for _ in range(k)] for _ in range(4)]; pr=lambda w:math.prod(prof['ACGT'.index(c)][j] for j,c in enumerate(w))
        ok('BA2C',ch02.most_probable(t,k,prof)==max((t[i:i+k] for i in range(len(t)-k+1)),key=pr))
        ws=sorted(set(t[i:i+3] for i in range(len(t)-2)))
        og=ch03.overlap_graph(ws); ok('BA3C',{(a,b) for a in og for b in og[a]}=={(a,b) for a in ws for b in ws if a[1:]==b[:-1]})
        g=ch03.de_bruijn_from_text(k+1,t); ok('BA3D',sorted((a,b) for a in g for b in g[a])==sorted((t[i:i+k],t[i+1:i+k+1]) for i in range(len(t)-k)))
    # known samples (Rosalind sample datasets, recalled)
    ok('BA3K',sorted(ch03.contigs('ATG ATG TGT TGG CAT GGA GAT AGA'.split()))==sorted('AGA ATG ATG CAT GAT TGGA TGT'.split()))
    ok('BA3M',sorted(map(tuple,ch03.unbranched_paths({1:[2],2:[3],3:[4,5],6:[7],7:[6]})),key=str) in [sorted([(1,2,3),(3,4),(3,5),(6,7,6)],key=str),sorted([(1,2,3),(3,4),(3,5),(7,6,7)],key=str)])
    ok('BA6F',ch06.chromosome_to_cycle([1,-2,-3,4])==[1,2,4,3,6,5,7,8]); ok('BA6G',ch06.cycle_to_chromosome([1,2,4,3,6,5,7,8])==[1,-2,-3,4])
    ok('BA6H',sorted(map(sorted,ch06.colored_edges([[1,-2,-3],[4,5,-6]])))==sorted(map(sorted,[(2,4),(3,6),(5,1),(8,9),(10,12),(11,7)])))
    ok('BA6I',ch06.canonical(ch06.graph_to_genome([(2,4),(3,6),(5,1),(7,9),(10,12),(11,8)]))==ch06.canonical([[1,-2,-3],[-4,5,-6]]))
    ok('BA6J',sorted(map(sorted,ch06.two_break_on_edges([(2,4),(3,8),(7,5),(6,1)],1,6,3,8)))==sorted(map(sorted,[(2,4),(3,1),(7,5),(6,8)])))
    ok('BA6K',ch06.canonical(ch06.two_break_on_genome([[1,-2,-4,3]],1,6,3,8))==ch06.canonical([[1,-2],[-4,3]]))
    ok('BA6C',ch06.two_break_distance([[1,2,3,4,5,6]],[[1,-3,-6,-5],[2,-4]])==3); ok('BA6B',ch06.breakpoints([3,4,5,-12,-8,-7,-6,1,2,10,9,-11,13,14])==8)
    # BA6D: BFS truth on small genomes
    def bfs(Pg,Q):
        from collections import deque
        key=lambda g:tuple(ch06.canonical(g)); seen={key(Pg):0}; q=deque([Pg])
        while q:
            g=q.popleft()
            if key(g)==key(Q): return seen[key(g)]
            e=ch06.colored_edges(g)
            for (a,b),(c,d) in itertools.combinations(e,2):
                for x in ((a,b,c,d),(a,b,d,c)):
                    h=ch06.two_break_on_genome(g,*x)
                    if key(h) not in seen: seen[key(h)]=seen[key(g)]+1; q.append(h)
    for _ in range(15):
        p=list(range(1,5)); R.shuffle(p); p=[x*R.choice((1,-1)) for x in p]; q=list(range(1,5)); R.shuffle(q); q=[x*R.choice((1,-1)) for x in q]
        A=[p[:2],p[2:]]; B=[q]
        d=bfs(A,B); ok('BA6C/D vs BFS',ch06.two_break_distance(A,B)==d==len(ch06.shortest_rearrangement(A,B))-1,(A,B,d))
    # ---- clustering against scikit-learn / scipy
    from sklearn.cluster import KMeans; from scipy.cluster.hierarchy import linkage; from scipy.spatial.distance import squareform
    for s in range(8):
        rng=np.random.default_rng(s); X=np.vstack([rng.normal(c,1.2,(15,3)) for c in rng.uniform(0,15,(3,3))]); rng.shuffle(X); k=3
        km=KMeans(k,init=X[:k],n_init=1,algorithm='lloyd',tol=0,max_iter=1000).fit(X); ok('BA8C',np.allclose(np.sort(ch08.lloyd(k,3,X.tolist()),0),np.sort(km.cluster_centers_,0),atol=1e-6))
        C=X[:k]; ok('BA8B',abs(ch08.distortion(C.tolist(),X.tolist())-np.mean([min(sum((a-b)**2 for a,b in zip(x,c)) for c in C) for x in X]))<1e-9)
        ff=[X[0]]
        for _ in range(k-1): ff.append(max(X,key=lambda x:min(math.dist(x,c) for c in ff)))
        ok('BA8A',np.allclose(ch08.farthest_first(k,3,X.tolist()),ff))
        C=[list(x) for x in X[:k]]; beta=1.3
        for _ in range(100):
            Rm=[[math.exp(-beta*math.dist(x,c)) for c in C] for x in X]; Rm=[[v/sum(r) for v in r] for r in Rm]
            C=[[sum(Rm[i][j]*X[i][d] for i in range(len(X)))/sum(Rm[i][j] for i in range(len(X))) for d in range(3)] for j in range(k)]
        ok('BA8D',np.allclose(ch08.soft_kmeans(k,3,beta,X.tolist()),C,atol=1e-6))
        D=np.sqrt(((X[:12,None]-X[:12])**2).sum(2)); Z=linkage(squareform(D,checks=False),'average'); cl={i:[i+1] for i in range(12)}; exp=[]
        for i,(a,b,_,_) in enumerate(Z): cl[12+i]=cl[int(a)]+cl[int(b)]; exp.append(sorted(cl[12+i]))
        ok('BA8E',[sorted(c) for c in ch08.hierarchical_clustering(12,D.tolist())]==exp)
    # BA8D Rosalind sample (recalled): k=2,m=2,beta=2.7
    pts=[[1.3,1.1],[1.3,0.2],[0.6,2.8],[3.0,3.2],[1.2,0.7],[1.4,1.6],[1.2,1.0],[1.2,1.1],[0.6,1.5],[1.8,2.6],[1.2,1.3],[1.2,1.0],[0.0,1.9]]
    ok('BA8D sample',np.allclose(ch08.soft_kmeans(2,2,2.7,pts),[[1.662,2.623],[1.075,1.148]],atol=2e-3),ch08.soft_kmeans(2,2,2.7,pts))
    # ---- chapter 9 by naive string work
    for _ in range(40):
        t=dna(R.randint(15,50))+'$'; n=len(t); sa=sorted(range(n),key=lambda i:t[i:])
        ok('BA9G',ch09.suffix_array(t)==sa); rot=sorted(t[i:]+t[:i] for i in range(n)); b=''.join(r[-1] for r in rot)
        ok('BA9I',ch09.bwt(t)==b); ok('BA9J',ch09.inverse_bwt(b)==t)
        i=R.randrange(n); c=b[i]; nth=b[:i+1].count(c); firsts=[j for j,r in enumerate(rot) if r[0]==c]; ok('BA9K',ch09.last_to_first(b,i)==firsts[nth-1])
        pats=[dna(R.randint(1,4)) for _ in range(5)]; cnt=[len(re.findall(f'(?={p})',t)) for p in pats]
        ok('BA9L',ch09.bw_matching(b,pats)==cnt); ok('BA9M',ch09.better_bw_matching(b,pats)==cnt)
        pos=sorted(i for p in pats for i in range(n) if t.startswith(p,i))
        ok('BA9N',ch09.match_with_bwt(t[:-1],pats)==pos); ok('BA9H',ch09.match_with_suffix_array(t[:-1],pats)==pos); ok('BA9B',sorted(ch09.trie_matching(t,pats))==sorted(set(pos)))
        d=R.randint(1,2); pats=[dna(R.randint(5,7)) for _ in range(3)]
        ok('BA9O',ch09.approximate_match_with_bwt(t[:-1],pats,d)==sorted(i for p in pats for i in range(n-len(p)) if H(t[i:i+len(p)],p)<=d),(t,pats,d))
        K=R.randint(2,5); ok('BA9Q',ch09.partial_suffix_array(t,K)==[(i,s) for i,s in enumerate(sa) if s%K==0])
        lcp=[0]+[next((j for j in range(n) if t[sa[i]+j:sa[i]+j+1]!=t[sa[i-1]+j:sa[i-1]+j+1]),0) for i in range(1,n)]; ok('lcp',ch09.lcp_array(t,sa)==lcp)
        # naive suffix tree: compress a suffix trie
        root={}
        for i in range(n):
            u=root
            for ch in t[i:]: u=u.setdefault(ch,{})
        lab=[]
        def walk(u):
            for ch,v in u.items():
                s=ch
                while len(v)==1: (c2,v),=v.items(); s+=c2
                lab.append(s); walk(v)
        walk(root); ok('BA9C',sorted(ch09.suffix_tree(t))==sorted(lab)); ok('BA9R',sorted(ch09.suffix_tree_from_array(t,sa,lcp))==sorted(lab))
        s=t[:-1]; subs=lambda x:{x[i:j] for i in range(len(x)) for j in range(i+1,len(x)+1)}
        rep=max((w for w in subs(s) if len(re.findall(f'(?={w})',s))>1),key=len,default=''); ok('BA9D',len(ch09.longest_repeat(s))==len(rep))
        u=dna(R.randint(15,40)); ok('BA9E',len(ch09.longest_shared(s,u))==max(map(len,subs(s)&subs(u)),default=0)); ns=subs(s)-subs(u)
        if ns: ok('BA9F',len(ch09.shortest_nonshared(s,u))==min(map(len,ns)))
    ok('BA9P',ch09.tree_coloring({0:[],1:[],2:[0,1],3:[],4:[],5:[3,2],6:[],7:[4,5,6]},{0:'red',1:'red',3:'blue',4:'blue',6:'red'})=={0:'red',1:'red',2:'red',3:'blue',4:'blue',5:'purple',6:'red',7:'purple'})
    # ---- BA10G: enumerate every legal path
    def all_paths(m,L):
        def go(state,i,j):  # i letters used, j = column index of state
            if i==L and j==m: yield []
            for nxt,di,dj in ((f'I{j}',1,0),(f'M{j+1}',1,1),(f'D{j+1}',0,1)):
                if i+di<=L and j+dj<=m:
                    for rest in go(nxt,i+di,j+dj): yield [nxt]+rest
        yield from go('S',0,0)
    for s in range(12):
        r=random.Random(s); al=[''.join('-' if r.random()<.2 else r.choice('ABC') for _ in range(4)) for _ in range(5)]; x=''.join(r.choice('ABC') for _ in range(r.randint(2,4)))
        a=(x,.35,.01,list('ABC'),al); T,E=ch10._profile(.35,list('ABC'),al,.01); m=sum(k.startswith('M') for k in T)
        if m==0: continue
        best=max(ch10._profile_joint(a,p) for p in all_paths(m,len(x))); got=ch10._profile_joint(a,ch10.align_to_profile(*a)); ok('BA10G',abs(best-got)<1e-9,(al,x,best,got))
    # ---- chapter 11 by enumeration
    M=ch11.MASS
    def peptides(total,alphabet):
        def go(left):
            if left==0: yield ''
            for a in alphabet:
                if M[a]<=left: yield from (a+r for r in go(left-M[a]))
        yield from go(total)
    def sc(p,v):
        at=0;s=0
        for a in p: at+=M[a]; s+=v[at-1]
        return s
    for s in range(25):
        r=random.Random(s); pep=''.join(r.choice(core.AMINO) for _ in range(r.randint(2,3))); v=[r.randint(-6,9) for _ in range(sum(M[a] for a in pep))]
        allp=list(peptides(len(v),core.AMINO)); top=max(sc(p,v) for p in allp)
        ok('BA11E',sc(ch11.sequence_peptide(v),v)==top)
        ok('BA11C/D',ch11.same_mass(ch11.vector_to_peptide(ch11.peptide_vector(pep)))==ch11.same_mass(pep) and sum(ch11.peptide_vector(pep))==len(pep))
        for th in (0,5,12):
            inside=[p for p in allp if all(0<=sc(p[:i],v)<=30 for i in range(1,len(p)+1)) and sc(p,v)>=th]
            ok('BA11H',ch11.spectral_dictionary_size(v,th,30)==len(inside)); pr=sum(20.0**-len(p) for p in inside); ok('BA11I',abs(ch11.spectral_dictionary_probability(v,th,30)-pr)<=1e-9*max(pr,1e-30))
            pr=sum(20.0**-len(p) for p in allp if sc(p,v)>=th); ok('exact dictionary',abs(ch11.exact_dictionary_probability(v,th)-pr)<=1e-9*max(pr,1e-30))
        prot=''.join(r.choice(core.AMINO) for _ in range(120)); cand=[prot[i:j] for i in range(120) for j in range(i+1,min(i+8,121)) if sum(M[a] for a in prot[i:j])==len(v)]
        got=ch11.identify_peptide(v,prot); ok('BA11F',(got=='' and not cand) or (cand and sc(got,v)==max(sc(c,v) for c in cand)))
        # BA11J brute force: choose which residues are modified and by how much
        k=r.randint(1,2); n=len(v)+r.randint(-15,15); v2=[r.randint(-6,9) for _ in range(n)]; best=None; base=[M[a] for a in pep]
        for mods in range(k+1):
            for idx in itertools.combinations(range(len(pep)),mods):
                def rec(i,at,s,used):
                    nonlocal best
                    if i==len(pep):
                        if at==n and (best is None or s>best): best=s
                        return
                    if i in idx:
                        for m in range(1,n-at+1):
                            if m!=base[i]: rec(i+1,at+m,s+v2[at+m-1],used+1)
                    elif at+base[i]<=n: rec(i+1,at+base[i],s+v2[at+base[i]-1],used)
                rec(0,0,0,0)
        got=ch11.align_modified(pep,list(v2),k); gs=None if got is None else ch11.modified_score(got,v2,k,pep)
        ok('BA11J',gs==best,(pep,k,n,got,gs,best))
    sv=[[r.randint(-5,9) for _ in range(sum(M[a] for a in prot[10:13]))]]; g=ch11.search_spectra(sv,prot,-99); ok('BA11G',g==[ch11.identify_peptide(sv[0],prot)] and ch11.search_spectra(sv,prot,10**6)==[])


    assert not bad, sorted({b[0] for b in bad})
    assert len(set(done)) >= 58
