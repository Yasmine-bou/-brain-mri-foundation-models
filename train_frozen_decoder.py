"""Decodeur entrainable sur encodeur gele (pretrained / random) - FeTA.

Encodeur : gele (requires_grad=False, eval). Decodeur : meme architecture ResEncL,
initialise avec la meme graine pour pretrained et random.
Entrainement : uniquement les cas de splits_final.json['train'] (jamais val/test).
Usage (cluster, conteneur) :
  python train_frozen_decoder.py --mode random --dry-run
  python train_frozen_decoder.py --mode pretrained --n-train 48 --iters 1000
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frozen_encoder import make_frozen_encoder
from ssl3d_dataset import SSL3DDataset
from nnunetv2.utilities.get_network_via_name import get_network_from_name

CKPT = ("/opt/nnunet_resources/models/BaseMAETrainerExtendedHealth__nnsslPlans__onemmiso"
        "/fold_all/checkpoint_best.pth")
ROOT = Path.home() / "nnunet" / "nnUNet_preprocessed"
NCLS = 8


class FrozenEncoderDecoder(nn.Module):
    def __init__(self, mode, seed):
        super().__init__()
        self.encoder = make_frozen_encoder(mode, CKPT if mode == "pretrained" else None)
        torch.manual_seed(seed)  # meme init du decodeur pour pretrained et random
        net = get_network_from_name(arch_class_name="ResEncL", input_channels=1,
                                    output_channels=NCLS, allow_init=True,
                                    deep_supervision=False)
        self.decoder = net.decoder
        self.decoder.encoder = self.encoder  # partage l'encodeur gele (pas de 2e copie)
        del net

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()  # l'encodeur reste toujours en eval
        return self

    def forward(self, x):
        with torch.no_grad():
            skips = self.encoder(x)
        out = self.decoder(skips)
        return out[0] if isinstance(out, (list, tuple)) else out


def dice_ce_loss(logits, target):
    ce = F.cross_entropy(logits, target, ignore_index=-1)
    valid = (target >= 0).unsqueeze(1).float()
    p = logits.softmax(1) * valid
    oh = F.one_hot(target.clamp(min=0), NCLS).permute(0, 4, 1, 2, 3).float() * valid
    dims = (0, 2, 3, 4)
    inter = (p * oh).sum(dims)
    den = p.sum(dims) + oh.sum(dims)
    dice = (2 * inter + 1e-5) / (den + 1e-5)
    return ce + (1 - dice[1:].mean())


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    scores = {c: [] for c in range(1, NCLS)}
    for b in loader:
        x, y = b["image"].to(device), b["mask"].to(device)
        pred = model(x).argmax(1)
        valid = y >= 0
        for c in range(1, NCLS):
            g, p = (y == c) & valid, (pred == c) & valid
            if g.sum() == 0:
                continue
            scores[c].append((2 * (g & p).sum() / (g.sum() + p.sum())).item())
    model.train()
    return {c: (float(np.mean(v)) if v else float("nan")) for c, v in scores.items()}


def checksum(module):
    return sum(p.double().sum().item() for p in module.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pretrained", "random"], required=True)
    ap.add_argument("--n-train", type=int, default=48)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--patch", type=int, default=160)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--eval-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.dry_run:
        a.iters, a.eval_every, a.workers = 3, 3, 0

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda"
    root = Path(a.root)

    # --- donnees : seulement les cas train de splits_final.json ---
    splits = json.load(open(root / "Dataset101_FeTA" / "splits_final.json"))[0]
    allowed = set(splits["train"])
    full = SSL3DDataset(root, "feta", "train", patch_size=a.patch, sampling="foreground")
    idx = [i for i, p in enumerate(full.images) if p.name[:-len(".b2nd")] in allowed]
    assert len(idx) == len(allowed), (len(idx), len(allowed))
    order = np.random.default_rng(a.subset_seed).permutation(len(idx))[:a.n_train]
    idx = [idx[j] for j in order]
    train_loader = DataLoader(Subset(full, idx), batch_size=min(a.batch_size, len(idx)),
                              shuffle=True, num_workers=a.workers, drop_last=True)
    val_ds = SSL3DDataset(root, "feta", "val", patch_size=a.patch)
    if a.dry_run:
        val_ds = Subset(val_ds, range(2))
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=a.workers)
    print(f"cas d'entrainement: {len(idx)} | cas de validation: {len(val_ds)}")

    # --- modele ---
    model = FrozenEncoderDecoder(a.mode, a.seed).to(device)
    model.train()
    assert not any(p.requires_grad for p in model.encoder.parameters())
    params = [p for p in model.parameters() if p.requires_grad]
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    n_dec = sum(p.numel() for p in params)
    print(f"encodeur gele: {n_enc / 1e6:.1f}M params | decodeur entrainable: {n_dec / 1e6:.1f}M params")
    chk0 = checksum(model.encoder)

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.iters)
    scaler = torch.cuda.amp.GradScaler(enabled=a.amp)

    def batches():
        while True:
            for b in train_loader:
                yield b

    it_batches, t0 = batches(), time.time()
    for it in range(1, a.iters + 1):
        b = next(it_batches)
        x, y = b["image"].to(device), b["mask"].to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=a.amp):
            logits = model(x)
        loss = dice_ce_loss(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if it % 10 == 0 or it <= 3:
            print(f"iter {it}/{a.iters} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
        if it % a.eval_every == 0 or it == a.iters:
            d = evaluate(model, val_loader, device)
            print(f"  [val] Dice moyen classes 1-7: {np.nanmean(list(d.values())):.4f}", flush=True)

    assert checksum(model.encoder) == chk0, "L'ENCODEUR A CHANGE !"
    print("OK : poids de l'encodeur strictement inchanges")

    res = {"mode": a.mode, "n_train": len(idx), "iters": a.iters, "seed": a.seed,
           "val_dice": evaluate(model, val_loader, device)}
    res["val_dice_mean"] = float(np.nanmean(list(res["val_dice"].values())))
    if a.eval_test:
        test_ds = SSL3DDataset(root, "feta", "test", patch_size=a.patch)
        res["test_dice"] = evaluate(model, DataLoader(test_ds, batch_size=1, num_workers=a.workers), device)
        res["test_dice_mean"] = float(np.nanmean(list(res["test_dice"].values())))
    name = ("dryrun_" if a.dry_run else "") + f"{a.mode}_n{len(idx)}_seed{a.seed}"
    out = Path(a.out) if a.out else Path.home() / "frozen_decoder" / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "results.json", "w"), indent=2)
    print("Resultats ->", out / "results.json")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
