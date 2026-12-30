"""Input = belief about the RETURNS of known ways from here, (mean, joint covariance), against Neon's two
breaks and against one of the lead's own: same belief about returns, shown at different times."""
import numpy as np
f=lambda S: np.round(np.array(S,float),3).tolist()
print("corridor, at x1 (own acts pay 0). ways: go on and take theta / go on and take 0")
for name,th in (("probe said +1",1.),("probe said -1",-1.)): print("  ",name,"mean",[th,0],"cov",f([[0,0],[0,0]]),"worth",max(th,0.))
print("   without place or horizon the one-step belief at x1 is (0,0) in both")
s2=1.; m=2
print("hub (act again, m=2) and dead end (one act). ways: always try / always safe")
print("   hub      mean",[0,0],"cov",f([[m*m*s2,0],[0,0]]),"\n   dead end mean",[0,0],"cov",f([[s2,0],[0,0]]))
print("shown when? theta=+-1, two uses, ways always try/always safe: same mean and cov 4 for the try way")
print("   shown after use 1: worth", .5*(1+1)+.5*(-1+0), "  shown only at the end: worth", 0.)
