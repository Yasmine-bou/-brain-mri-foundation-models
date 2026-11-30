import glob
import os
import re
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import r2_score

DATASETS = ["Dataset101_FeTA", "Dataset102_BOBs"]
MODES = ["pretrained", "random"]
MARKERS = {"train": "o", "val": "s", "test": "^"}
COLORS = {"train": "tab:blue", "val": "tab:orange", "test": "tab:green"}


def load(mode, ds):
    X, split, names = [], [], []
    for sp in MARKERS:
        for f in sorted(glob.glob(f"data/latents_{mode}/{ds}/{sp}/*.npz")):
            X.append(np.load(f)["pooled"])
            split.append(sp)
            names.append(os.path.basename(f)[:-4])
    return np.array(X), np.array(split), names


fig, axes = plt.subplots(2, 2, figsize=(13, 10))
sc_bobs = None

for i, mode in enumerate(MODES):
    for j, ds in enumerate(DATASETS):
        X, split, names = load(mode, ds)
        Xs = StandardScaler().fit_transform(X)
        pca = PCA(n_components=2).fit(Xs)
        Z = pca.transform(Xs)
        ev = pca.explained_variance_ratio_ * 100
        ax = axes[i, j]
        if "BOBs" in ds:
            age = np.array([int(re.search(r"ses-(\d+)mo", n).group(1)) for n in names])
            for sp, mk in MARKERS.items():
                m = split == sp
                sc_bobs = ax.scatter(
                    Z[m, 0],
                    Z[m, 1],
                    c=age[m],
                    cmap="viridis",
                    vmin=1,
                    vmax=8,
                    marker=mk,
                    edgecolor="k",
                    lw=0.4,
                    s=45,
                )
            groups = np.array([n.split("_")[0] for n in names])
            model = make_pipeline(
                StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 20))
            )
            pred = cross_val_predict(
                model, X, age, groups=groups, cv=GroupKFold(n_splits=5)
            )
            print(
                f"BOBs {mode:10s} : R2 (prediction de l'age, CV par sujet) = {r2_score(age, pred):.3f}"
            )
        else:
            for sp, mk in MARKERS.items():
                m = split == sp
                ax.scatter(
                    Z[m, 0],
                    Z[m, 1],
                    color=COLORS[sp],
                    marker=mk,
                    edgecolor="k",
                    lw=0.4,
                    s=45,
                    label=sp,
                )
            ax.legend(fontsize=8)
        ax.set_title(f"{mode} - {ds.split('_')[1]} ({len(X)} cas)")
        ax.set_xlabel(f"PC1 ({ev[0]:.0f} %)")
        ax.set_ylabel(f"PC2 ({ev[1]:.0f} %)")

fig.colorbar(sc_bobs, ax=axes[:, 1].tolist(), label="age (mois)")
fig.suptitle(
    "Latents d'encodeur gele : pre-entraine vs aleatoire  (o train, carre val, triangle test)"
)
os.makedirs("data", exist_ok=True)
fig.savefig("data/pca_compare.png", dpi=130, bbox_inches="tight")
print("Figure : data/pca_compare.png")
