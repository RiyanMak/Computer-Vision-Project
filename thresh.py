import torch
from src.embed import make_head
from train import embed, groups
val = torch.load('outputs/b51/val.pt')
head = make_head()
head.load_state_dict(torch.load('outputs/b51/head.pt'))
head.eval()
def sims(h):
    pos, neg = [], []
    with torch.no_grad():
        for tracks in groups(val):
            r = embed(h, val['feats'][[t[0] for t in tracks]])
            q = embed(h, val['feats'][[t[-1] for t in tracks]])
            s = q @ r.T
            pos.append(s.diag())
            neg.append(s[~torch.eye(len(tracks), dtype=torch.bool)])
    return torch.cat(pos), torch.cat(neg)
p0, n0 = sims(None)
p1, n1 = sims(head)
rec = float((p0 >= 0.85).float().mean())
t = float(torch.quantile(p1, 1 - rec))
print(f'plain thresh 0.85 pos kept {rec:.3f} neg kept {float((n0 >= 0.85).float().mean()):.3f}')
print(f'head thresh {t:.3f} pos kept {float((p1 >= t).float().mean()):.3f} neg kept {float((n1 >= t).float().mean()):.3f}')
