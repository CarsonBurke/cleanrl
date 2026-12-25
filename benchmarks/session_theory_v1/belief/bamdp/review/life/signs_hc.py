# practices until a skill is found by the two piles (signs: 2K(m+1)+2F(M+1)+4) and the lower bound ((K-F)m+F M), in thousand steps; episode = 1000 steps
K=34
for K,name in ((34,"34 wants"),(4,"4 wants")):
  for m in (2,7):
    for F in (1,3):
      for M in (10,50,200):
        F_=min(F,K); up=2*K*(m+1)+2*F_*(M+1)+4; lo=(K-F_)*m+F_*M
        print(f"{name}: sign after {m}k, F={F_}, pays more than the earner after {M}k: below {lo}k, rule {up}k practice steps; life needed at alpha=1/2, C=0, flat earner: {3*lo}k to {3*up}k")
