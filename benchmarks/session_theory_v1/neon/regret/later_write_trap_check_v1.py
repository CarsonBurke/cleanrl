# Astra's two-write trap (483): one hidden bit, beliefs before the first write .04,.06,.55,.95, one bit of room, then a report right with chance 2/3, then a guess.
from itertools import combinations, product
b=(.04,.06,.55,.95); m=(.05,.05,.60,.30)
def split(g):                                                                  # g: code per belief; later write and guess best
    t=0
    for k in(0,1):
        M=sum(m[i] for i in range(4) if g[i]==k)
        if M: z=sum(m[i]*b[i] for i in range(4) if g[i]==k)/M; t+=M*max(1-z,2/3,z)
    return t
print('best of all splits %.4f'%max((split(g),g) for g in product((0,1),repeat=4))[0],' rest {.04,.06}{.55,.95} %.4f'%split((0,0,1,1)))
print('single moves from the rest:',{b[i]:round(split(tuple(1-c if j==i else c for j,c in enumerate((0,0,1,1)))),4) for i in range(4)})
W={'guess 0':lambda x:1-x,'guess 1':lambda x:x,'follow the report':lambda x:2/3,'against it':lambda x:1/3}
for S in combinations(W,2): print(S,'%.4f'%sum(m[i]*max(W[w](b[i]) for w in S) for i in range(4)))
