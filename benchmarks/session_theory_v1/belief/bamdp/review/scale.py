# closed form for the family: one probe (cost c), default (cost d) everywhere else, 2 bets (cost 1/2 each), J=1+TSA targets, all others served by the default plan
def rule(J,c,d,N):
    inv=(J-3)/d+1/c+2*2; e=J/inv; q=(1/c+4)/inv
    # per episode loss e until info (probe or bet), chance q
    return e*(1-(1-q)**N)/q
for T,S,A in [(1,1,4),(2,2,2),(4,1,4),(1,4,4),(1,1,16),(4,4,4),(16,4,4),(4,16,4)]:
    J=1+T*S*A; c=1e-6; d=1e-12; N=10**9
    print(T,S,A,'1+TSA',J,'ratio',rule(J,c,d,N)/min(c,N*d))
