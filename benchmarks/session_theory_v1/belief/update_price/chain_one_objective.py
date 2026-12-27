# Astra's chain of places: hidden sign at each, act amplitude sqrt(e), pay g m sqrt(e) - k e, next place reached with chance e,
# reached AND told with chance e/(1+e). True worth of being told (D) by the full recursion, against a price of knowledge whose
# better-told actor climbs (a) pay alone, (b) pay plus what the move goes on to teach. Both priced as the gain from the act chosen.
import numpy as np
e = np.linspace(0, 1, 200001)
def solve(places):
    U = D = 0.0; out = []
    for g, k in reversed(places):
        blind = -(k - U) * e + D * e / (1 + e); told = g * np.sqrt(e) + blind
        pay = -k * e                                      # what an actor that climbs this place's pay alone sees
        alone = (g * np.sqrt(e) + pay).max() - pay.max()  # (a)
        U, D = blind.max(), told.max() - blind.max()      # (b) is this very difference
        out.append((U, D, alone, e[blind.argmax()]))
    return out[::-1]
for name, places in (("three places", [(0, 17/36), (.5, .25), (2, 1)]), ("last removed", [(0, 17/36), (.5, .25)])):
    for j, (U, D, alone, act) in enumerate(solve(places), 1):
        print("%s, place %d: worth untold %.4f, told adds %.4f, pay-alone price %.4f, untold move %.3f" % (name, j, U, D, alone, act))
