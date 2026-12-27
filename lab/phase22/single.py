"""Test Proposition 1 against the best clairvoyant schedule per realized mask.
One arrival per time, both stage orders, all binary read grants, 0..2 slots."""
from itertools import product, combinations
from functools import cache

def subsets(pool,n):
    for k in range(min(n,len(pool))+1):
        yield from combinations(pool,k)

def check(mask,visits):
    @cache
    def opt(i,pool):
        if i==len(visits):return 0
        event,n=visits[i]
        if event=="A":return opt(i+1,pool+(n,))
        if event=="K":return max(opt(i+1,kept) for kept in subsets(pool,n))
        return max(sum(mask[t] for t in read)+opt(i+1,tuple(t for t in pool if t not in read))
                   for read in subsets(pool,n))
    target=opt(0,())
    opt.cache_clear()
    pool=[]
    h=0
    for event,n in visits:
        if event=="A":
            current=n
            pool.append(current)
            continue
        # The current bit is unavailable. Older bits are all known.
        candidates=[j for j in pool if j==current or mask[j]]
        candidates.sort(key=lambda j:j==current)
        chosen=candidates[:n]
        if event=="K":pool=chosen
        else:
            h+=sum(mask[j] for j in chosen)
            pool=[j for j in pool if j not in chosen]
    assert h==target,(mask,visits,h,target)

if __name__=="__main__":
    assert __debug__
    count=0
    for n in range(1,5):
        for spec in product(tuple(product(range(2),range(3),range(2))),repeat=n):
            visits=[]
            for i,(grant,k,rev) in enumerate(spec):
                visits.append(('A',i))
                ops=[('R',grant),('K',k)]
                visits.extend(ops[::-1] if rev else ops)
            for mask in product(range(2),repeat=n):
                check(mask,visits)
                count+=1
    print("PASS mask and schedule pairs",count)
