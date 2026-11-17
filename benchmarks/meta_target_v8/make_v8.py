"""One-off generator: derives meta_target_v8 from v7 (kept for provenance)."""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)


rep("# Meta-target v7: v6 with a student preconditioner", """# Meta-target v8: v7 with a meta-learned global log-scale on the credit that has its own, faster meta learning rate.
# v7's teacher found the direction (credit-advantage correlation 0.8-0.97 by 1M) but its steps stayed ~10x smaller
# than PPO's (per-update KL ~0.0015 vs ~0.01-0.02). Meta-Adam moves each parameter by about its lr per meta-step
# whatever the gradient's size, so at lr 1e-4 the credit's log-magnitude grew ~1e-3 per meta-step: the ~1.1-1.6
# nats of growth a PPO-sized step needs take more meta-steps than a lifetime has (~490). The step size is one
# scalar with a consistent gradient, the kind of quantity BMG meta-learns; giving it lr 1e-2 lets it cross e^+-5 in
# a lifetime. Adam's m / sqrt(v) still slows it when its gradient's sign is noisy, and the clip-higher held-out
# objective stops paying once the trial's ratios leave the clip range, which bounds it.
#
# v7 header follows.
# Meta-target v7: v6 with a student preconditioner""")
rep('''    meta_learning_rate: float = 1e-4
    """Adam learning rate of the meta-network"""''', '''    meta_learning_rate: float = 1e-4
    """Adam learning rate of the meta-network"""
    meta_scale_learning_rate: float = 1e-2
    """Adam learning rate of the credit's global log-scale"""''')
rep('''        self.log_step = zero_linear(lifetime_hidden, 1)
''', '''        self.log_step = zero_linear(lifetime_hidden, 1)
        self.log_scale = nn.Parameter(torch.zeros(()))  # global step size, on its own meta learning rate
''')
rep('''        scale = self.output_scale * self.log_step(memory[0]).exp()''',
    '''        scale = self.output_scale * (self.log_scale + self.log_step(memory[0])).exp()''')
rep('''        meta_optimizer = optim.Adam(meta.parameters(), lr=args.meta_learning_rate, eps=1e-8)''', '''        meta_optimizer = optim.Adam([
            {"params": [p for name, p in meta.named_parameters() if name != "log_scale"]},
            {"params": [meta.log_scale], "lr": args.meta_scale_learning_rate},
        ], lr=args.meta_learning_rate, eps=1e-8)''')
rep('''                        "rule/log_step": (info["scale"] / args.output_scale).log().reshape(()),
''', '''                        "rule/log_step": (info["scale"] / args.output_scale).log().reshape(()),
                        "rule/log_scale": meta.log_scale.detach().clone(),
''')
open(dst, "w").write(s)
