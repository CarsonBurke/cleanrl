"""What a critic loses by reading only today's landing forecasts from the memory (known linear-Gaussian laws)."""
import numpy as np

print(f"forgets another place's mean: loses {1/np.pi**.5:.4f} a turn of a best {1/np.pi**.5:.4f}")
c = {0: np.eye(2), 1: np.array([[1, .8 ** .5], [.8 ** .5, 1]])}
for j, C in c.items():
    print(f"history {j}: rows needed X'X has least eigenvalue {np.linalg.eigvalsh(np.linalg.inv(C) - np.eye(2)/2)[0]:.3f} (>= 0)")
a = np.linspace(-1, 1, 200_001); D = np.exp(-.8) - np.exp(-1)
def pay(C):                       # reading a*U + noise, then best phase for V, unit landing noise
    var = C[1, 1] - (a * C[0, 1]) ** 2 / (1 + a ** 2 * C[0, 0])
    return np.exp(-(var + 1) / 2) - D * a ** 2 / 2
p0, p1 = pay(c[0]), pay(c[1])
full, local = (p0.max() + p1.max()) / 2, ((p0 + p1) / 2).max()
print(f"cross term: full memory {full:.5f}, local read {local:.5f}, loss {full-local:.5f} a turn (bound {D/8:.5f}), "
      f"acts {abs(a[p0.argmax()]):.2f} and {abs(a[p1.argmax()]):.2f} against {abs(a[(p0+p1).argmax()]):.2f}")
