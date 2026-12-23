# Where do the huge logits come from? Per checkpoint: size of the features and weights at each stage of the actor.
import os, sys, numpy as np, torch
R = os.path.expanduser('~/src/bfu-train/runs/xs/'); torch.set_num_threads(3)
from allen_bot.policy import AllenPolicy
z = np.load('/tmp/dashhist.npz'); X = torch.from_numpy(z['A'][:800]); print('largest inputs', np.sort(np.abs(z['A']).max(0))[-6:].round(1), 'median abs', np.median(np.abs(z['A'])).round(3))
print('net              | trunk input rms | after layer 1 | after layer 2 (rms, max) | weight norm: layer1 layer2 | head weight norm dir throw dash slash | logit spread (p90-p10 of |a-b|): throw dash slash, dir top-minus-mean | critic feature rms')
for s in sys.argv[1:]:
    n, m = s.split(':'); sd = torch.load(f'{R}{n}/' + ('final.pt' if m == 'end' else f'ckpt_{m}M.pt'), map_location='cpu', weights_only=True); p = AllenPolicy.from_checkpoint(sd, obs_dim=X.shape[1], device='cpu', actor_only=True).eval(); H = {}
    lin = [x for x in p.actor_enc.trunk if isinstance(x, torch.nn.Linear)]
    if s == sys.argv[1]: print(p.actor_enc.trunk)
    for i, l in enumerate(lin): l.register_forward_hook(lambda mod, a, o, i=i: H.__setitem__(i, (a[0], o)))
    with torch.no_grad(): L = p.actor_logits(X)
    rms = lambda t: t.pow(2).mean().sqrt().item(); b = [(x[:, 1] - x[:, 0]).abs().numpy() for x in L[1:]]
    print(f"{n:10s} {m:>4s}M | {rms(H[0][0]):6.2f} | {rms(H[0][1]):7.2f} | {rms(H[1][1]):7.2f} {H[1][1].abs().max():8.1f} | {lin[0].weight.norm():6.1f} {lin[1].weight.norm():6.1f} | " + ' '.join(f'{h.weight.norm():5.2f}' for h in p.actor_heads) + ' | ' + ' '.join(f'{np.median(x):6.1f}' for x in b) + f' , {(L[0].max(1).values - L[0].mean(1)).median():6.1f}')
