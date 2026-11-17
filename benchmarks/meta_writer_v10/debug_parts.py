import sys; sys.path.insert(0, "tests")
import torch
import test_meta_writer_v10 as T
MW, V9 = T.MW, T.V9
args, layout, state, meta, gen = T.build()
with torch.no_grad():
    for p in meta.parameters():
        p.add_(0.02 * torch.randn_like(p))
old = T.reference(meta, args, layout)
P = MW.scope(meta.agent_rule(MW.agent_copies(meta.flat_rule(), T.AGENTS)), "")
def cmp(tag, a, b):
    d = (a - b).abs().max().item(); print(f"{tag:28s} maxabs={d:.2e} scale={b.abs().max().item():.2e}")
data = T.rollout()
n = T.AGENTS * T.ENVS
with torch.no_grad():
    tokens = torch.randn(n, T.STEPS, meta.token_features, device="cuda")
    ctx = torch.randn(n, args.row_dim, device="cuda")
    z = meta.reader(tokens, ctx, data["segments"], MW.scope(P, "reader."))
    for k in range(T.AGENTS):
        r = slice(k*T.ENVS, (k+1)*T.ENVS)
        cmp(f"reader agent{k}", z[r], old.reader(tokens[r], ctx[r], data["agent_segments"][k]))
    # single layer pieces, agent 0
    x = torch.randn(1, T.ENVS*T.STEPS, args.model_dim, device="cuda")
    for i, layer in enumerate(meta.reader.layers):
        pk = {k: v[:1] for k, v in MW.scope(P, f"reader.layers.{i}.").items()}
        cmp(f"layer{i} rev={layer.reverse}", layer(x, data["agent_segments"][0], pk), old.reader.layers[i](x, data["agent_segments"][0]))
    rows_p = MW.scope(P, "rows.")
    deltas = {g: torch.randn_like(state[g]) for g in MW.GROUPS}
    st = dict(state); st["memory"] = torch.randn_like(st["memory"])
    new, _ = meta.row_update(st, deltas, torch.zeros(T.AGENTS, device="cuda"), rows_p)
    ref, _ = old.rows(st, deltas, torch.zeros(T.AGENTS, device="cuda"))
    for g in ("memory", "narrow", "log_step"):
        cmp(f"rows {g}", new[g], ref[g])
    x = torch.randn(T.AGENTS, layout.tokens, args.row_dim, device="cuda")
    for i, layer in enumerate(old.rows.mix):
        cmp(f"encoder {i}", MW.agent_encoder_layer(layer, x, MW.scope(rows_p, f"mix.{i}.")), layer(x))
    h = torch.randn_like(x)
    cmp("gru", MW.agent_gru_cell(x, h, MW.scope(rows_p, "cell.")), old.rows.cell(x.flatten(0,1), h.flatten(0,1)).view_as(h))
    cmp("logit emb", MW.agent_embedding(rows_p["logit.weight"], old.rows.logits, layout.logits), old.rows.logit(old.rows.logits).expand_as(x))
