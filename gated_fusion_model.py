"""
Gated fusion model (Route 2) — study version.

Extracted verbatim (lines 57-98) from preprocess_transfer/train_ctfusion.py for
the model-code package. These three nn.Module classes are pure PyTorch and carry
no training/data dependencies. (The full training script additionally imports
FocalLoss from train67.py and reads cohort data; that pipeline code is part of
the analysis package, not shipped here.)

Route 2: a frozen SimCLR encoder produces per-patient 2,048-d CT embeddings that
are fused with a clinical trunk. GatedFusionHead injects CT through a per-sample
gate g = sigmoid(gate([c, t])) in (0, 1): concordant cases (A/D) -> g->0 (little
CT), discordant cases (B/C) -> g->1 (more CT). See manuscript Methods (Route 2).
"""
import torch


class Head(torch.nn.Module):
    def __init__(self, kind, n_clin, n_ct):
        super().__init__()
        self.kind = kind
        if kind == 'clinical':
            self.net = torch.nn.Sequential(torch.nn.Linear(n_clin, 128), torch.nn.ReLU(),
                                           torch.nn.Dropout(0.4), torch.nn.Linear(128, 2))
        elif kind == 'ct':
            self.net = torch.nn.Sequential(torch.nn.Linear(n_ct, 128), torch.nn.ReLU(),
                                           torch.nn.Dropout(0.4), torch.nn.Linear(128, 2))
        else:  # fusion / fusion_pca（拼接后单干路）
            self.net = torch.nn.Sequential(torch.nn.Linear(n_clin + n_ct, 128), torch.nn.ReLU(),
                                           torch.nn.Dropout(0.4), torch.nn.Linear(128, 2))
    def forward(self, x):
        return self.net(x)

class BranchHead(torch.nn.Module):
    """分支融合：临床干路 + CT 干路各自投影 → 拼接 → 分类。保临床主导、CT 注入 B/C 信号。"""
    def __init__(self, n_clin, n_ct, hid=64):
        super().__init__()
        self.clin = torch.nn.Sequential(torch.nn.Linear(n_clin, hid), torch.nn.ReLU(), torch.nn.Dropout(0.3))
        self.ct = torch.nn.Sequential(torch.nn.Linear(n_ct, hid), torch.nn.ReLU(), torch.nn.Dropout(0.3))
        self.fuse = torch.nn.Sequential(torch.nn.Linear(2 * hid, hid), torch.nn.ReLU(),
                                        torch.nn.Dropout(0.4), torch.nn.Linear(hid, 2))
    def forward(self, xc, xt):
        return self.fuse(torch.cat([self.clin(xc), self.ct(xt)], 1))

class GatedFusionHead(torch.nn.Module):
    """门控融合（新建）：临床干路恒在（保 yuanfa 先验/护 D），CT 干路经逐样本门控 g∈(0,1) 注入（救 B/C）。
    g=sigmoid(gate([c,t]))；分类用 [c, g·t]——一致例(A/D) g→0 少注入 CT、矛盾例(B/C) g→1 多注入 CT。"""
    def __init__(self, n_clin, n_ct, hid=64):
        super().__init__()
        self.clin = torch.nn.Sequential(torch.nn.Linear(n_clin, hid), torch.nn.ReLU(), torch.nn.Dropout(0.3))
        self.ct = torch.nn.Sequential(torch.nn.Linear(n_ct, hid), torch.nn.ReLU(), torch.nn.Dropout(0.3))
        self.gate = torch.nn.Sequential(torch.nn.Linear(2 * hid, hid), torch.nn.ReLU(),
                                        torch.nn.Linear(hid, 1), torch.nn.Sigmoid())
        self.cls = torch.nn.Sequential(torch.nn.Linear(2 * hid, 64), torch.nn.ReLU(),
                                       torch.nn.Dropout(0.4), torch.nn.Linear(64, 2))
    def forward(self, xc, xt):
        c = self.clin(xc); t = self.ct(xt)
        g = self.gate(torch.cat([c, t], 1))          # [B,1] 逐样本 CT 信任权重
        return self.cls(torch.cat([c, g * t], 1))    # 临床干路 + 门控 CT
