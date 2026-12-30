# Astra's paid sharing life, exact sums. N new endings, each with a fair bit: all the same (chance q) or each its own. Guess right pays 1, wrong 0, safe 3/4.
# Loss against someone told which law holds.  Bayes / always assume shared / never assume shared.
for q in(.5,.1,.01):
    for N in(5,20,100):
        b=sh=no=0
        for k in range(1,N):
            u=(1-q)*2.**(1-k); b+=min(q,u)/4; sh+=(1-q)/4; no+=q/4
        print('q',q,'N',N,'Bayes %.3f (bound %.3f) assume shared %.3f never %.3f'%(b,(1-q)/2,sh,no))
