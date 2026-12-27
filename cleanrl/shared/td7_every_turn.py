"""TD7 learners that live while they learn: two turns, each by the weights as they then are, then a pair of updates that can already draw those two rows.

``EveryTurn`` is a StackedTD7 of pay alone (no act noise, no other wants). Its first ``live`` arms get their turns inside ``train``; the rest get whole episodes from
the caller, as TD7 does. All arms share one learner's rule and one count of updates; what differs is only how old the acting weights are and how soon a row is learnt from.

Turns come in twos because updates do (critic; critic and actor). The act, the append and the tree's three sums are captured graphs, so a turn costs the host one
replay, one wait and one physics step.
"""

import numpy as np
import torch

from cleanrl.shared.td7_stack import FAN, StackedTD7, actor_net, adam, critic_net, kind, lap_huber, views, zs_net, zsa_net


class _Between:
    """Stands in for the graph of a pair: lives first, then learns."""

    def __init__(self, graph, turns):
        self.graph, self.turns = graph, turns

    def replay(self):
        self.turns()
        self.graph.replay()


class EveryTurn(StackedTD7):
    def __init__(self, *a, live, envs, **k):
        """``envs``: a vector env of ``live`` bodies, reset; its episodes must hold an even number of turns."""
        super().__init__(*a, **k)
        self.live, self.envs, self.living, self.earned = live, envs, False, np.zeros(live)
        if not live:
            return
        s, pin = self.state_dim, dict(pin_memory=True)
        self._obs, self._act, self._two = torch.zeros(live, 1, s, **pin), torch.zeros(live, 1, self.action_dim, **pin), torch.zeros(live, 2, self.row_dim, **pin)
        self.obs_np, self.act_np, self.two_np = self._obs.numpy()[:, 0], self._act.numpy()[:, 0], self._two.numpy()
        self._at = torch.zeros(1, dtype=torch.long, device=self.device)  # rows a living arm holds
        self._acted = torch.cuda.Event()
        # What the append writes while it is recorded lies in rows 0 and 1, before any arm has lived: put back to empty after.
        self._act_graph, self._keep_graph = self._record(self._think), self._record(self._keep)
        self.rows[:, :2], self.leaf[:, :2] = 0, 0
        self._replant()
        self.graph = _Between(self.graph, self._two_turns)

    def _record(self, work):
        graph = torch.cuda.CUDAGraph()
        work()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            work()
        torch.cuda.synchronize()
        return graph

    @torch.no_grad()
    def _think(self):
        n = self.live
        first = lambda net: [x[:n] for x in views(self.S[net], self.layouts[kind(net)][0], self.K)]
        obs = self._obs.to(self.device, non_blocking=True)
        want = torch.zeros(n, 1, self.want_dim, device=self.device)
        want[..., 0] = 1
        self._act.copy_(actor_net(first("actor"), obs, zs_net(first("fixed_encoder"), obs), want)[0], non_blocking=True)

    @torch.no_grad()
    def _keep(self):
        n, at = self.live, self._at
        both = torch.cat([at, at + 1])
        self.rows[:n].index_copy_(1, both, self._two.to(self.device, non_blocking=True))
        self.leaf[:n].index_copy_(1, both, self.S["max_priority"][:n, None].expand(-1, 2))
        node = at
        for below, above in ((self.leaf, self.low), (self.low, self.mid), (self.mid, self.top)):
            node = node // FAN  # rows at and at + 1 share it: at is even
            above[:n].index_copy_(1, node, below[:n].view(n, -1, FAN).index_select(1, node).sum(-1, dtype=torch.float64))
        self.last[:n] = at + 1

    def begin(self, obs):
        """The arms' bodies stand at ``obs``; every arm's rows so far are uploaded."""
        self.obs_np[:] = obs

    def step(self, row, action):
        """One turn of every living arm; fills ``row`` (live, row_dim)."""
        s, a = self.state_dim, self.action_dim
        row[:, :s], row[:, s : s + a] = self.obs_np, action
        obs, reward, ended, cut, info = self.envs.step(action)
        self.obs_np[:] = obs
        after = np.stack(info["final_observation"]) if cut.all() else obs
        assert cut.all() or not (cut.any() or ended.any()), "the lives go in step and end by the clock"
        row[:, s + a : 2 * s + a], row[:, -2], row[:, -1] = after, reward, 1 - ended
        self.earned += reward

    def _two_turns(self):
        if not self.living:
            return
        for i in range(2):
            self._act_graph.replay()
            self._acted.record(), self._acted.synchronize()
            self.step(self.two_np[:, i], self.act_np)
        self._at.fill_(self.size[0])
        self._keep_graph.replay()  # its upload is done before the next act is, so ``two_np`` is free again by then
        for k in range(self.live):
            self.size[k] += 2

    def train(self, counts):
        """A living arm lives as many turns as it takes updates, or none: all of them, or none."""
        lived = set(counts[: self.live])
        assert len(lived) <= 1 and all(n % 2 == 0 for n in lived) and all(t % 2 == 0 for t in self.steps[: self.live])
        self.living = lived not in (set(), {0})
        assert not self.living or max(counts) == counts[0], "no turn without its update"
        super().train(counts)
        self.living = False

    def _core(self, S, update_actor):
        net = {name: views(S[name], self.layouts[kind(name)][0], self._members(name)) for name in
               ("actor", "actor_target", "critic", "critic_target", "encoder", "fixed_encoder", "fixed_encoder_target")}
        at = lambda x: x.index_select(1, S["slot"]).squeeze(1)
        plan = S["schedule"].index_select(0, S["slot"]).squeeze(0)
        on, encoder_on, actor_on = plan[0] > 0, plan[6] > 0, plan[9] > 0
        s, a, batch = self.state_dim, self.action_dim, S["batch"]
        state, action, next_state = batch[..., :s], batch[..., s : s + a], batch[..., s + a : 2 * s + a]
        reward, alive, p = batch[..., -2], batch[..., -1], at(S["wants"])[:, 0]

        def encoder_loss(params):
            with torch.no_grad():
                next_zs = zs_net(params, next_state)
            loss = (zsa_net(params, zs_net(params, state), action) - next_zs).square().mean((1, 2))
            return loss.sum(), loss

        grads, (_, encoder_losses) = torch.func.grad_and_value(encoder_loss, has_aux=True)(net["encoder"])
        adam(S["encoder"], S["encoder_m"], S["encoder_v"], grads, S["encoder_owner"], encoder_on, plan[7], plan[8])

        seen = net["fixed_encoder_target"]
        zs2 = zs_net(seen, next_state)
        act2 = actor_net(net["actor_target"], next_state, zs2, p)[0]
        act2 = (act2 + (at(S["noise"]) * self.target_noise).clamp(-self.noise_clip, self.noise_clip)).clamp(-1, 1)
        worth = critic_net(net["critic_target"], next_state, act2, zsa_net(seen, zs2, act2), zs2, p)[..., 0].amin(1)
        target = reward + alive * self.gamma * torch.minimum(torch.maximum(worth, S["min_target"][:, None]), S["max_target"][:, None])
        here = net["fixed_encoder"]
        zs = zs_net(here, state)
        zsa = zsa_net(here, zs, action)

        def critic_loss(params):
            value = critic_net(params, state, action, zsa, zs, p)[..., 0]
            td = (value - target[:, None]).abs()
            loss = lap_huber(td, self.min_priority)
            return loss.sum(), (loss, td, value.mean((1, 2)))

        grads, (_, (critic_losses, td, q_mean)) = torch.func.grad_and_value(critic_loss, has_aux=True)(net["critic"])
        new_critic = adam(S["critic"], S["critic_m"], S["critic_v"], grads, S["critic_owner"], on, plan[1], plan[2])
        keep = lambda name, new: S[name].copy_(torch.where(on, new, S[name]))
        priority = td.amax(1).clamp(min=self.min_priority).pow(self.lap_alpha)
        S["priority"].copy_(priority)
        keep("max_priority", torch.maximum(S["max_priority"], priority.amax(1)))
        keep("running_max", torch.maximum(S["running_max"], target.amax(1)))
        keep("running_min", torch.minimum(S["running_min"], target.amin(1)))
        S["on"].copy_(plan[0])
        if update_actor:
            critic = views(new_critic, self.layouts["critic"][0], 2 * self.K)

            def actor_loss(params):
                act = actor_net(params, state, zs, p)[0]
                loss = -critic_net(critic, state, act, zsa_net(here, zs, act), zs, p)[..., 0].mean((1, 2))
                return loss.sum(), loss

            grads, (_, actor_losses) = torch.func.grad_and_value(actor_loss, has_aux=True)(net["actor"])
            adam(S["actor"], S["actor_m"], S["actor_v"], grads, S["actor_owner"], actor_on, plan[3], plan[4])
            facts = torch.stack([encoder_losses, critic_losses, q_mean, actor_losses], 1)
            S["metrics"][:, :4] = torch.where(on[:, None], facts, S["metrics"][:, :4])
        S["slot"].add_(1)
