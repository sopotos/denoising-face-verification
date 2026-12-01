# %% CELL 19 — [v19] DEFINITIONS : robustesse du resultat central (graines d'entrainement x graines de bruit)
# =============================================================================
# Question du reviewer : « le gain des debruiteurs 224 px natifs sur le median est-il stable ou tient-il a UNE graine ? »
#  - entraine 2 graines supplementaires (s2, s3) de DnCNN et NAFNet a 224 px ; s1 = modeles deja entraines (tags 'dncnn'/'nafnet')
#  - evalue clean / noisy / median3 / n224_{dncnn,nafnet}_s{1,2,3} sur LFW, 3 reconnaisseurs, 3 graines de bruit
#  - resume : moyenne et ecart-type par architecture, difference appariee median - reseau pour chacune des 9 combinaisons
# Reutilise la cellule 17 (v18). Les AUC de s1 a la graine de bruit FROZEN_SEED sont repris de v18_main_*.npz (pas recalcules).
# =============================================================================
V19 = dict(train_seeds=(1, 2, 3), noise_seeds=(2026, 2027, 2028), kinds=("vggface2", "casia", "arcface_r100"))
V19_MODELS = {}                      # 'dncnn_s1' -> debruiteur


def _v19_tag(arch, s):
    return arch if s == 1 else f"{arch}_s{s}"                    # s1 = fichiers existants (dncnn224_best.pth ...)


def v19_train_seeds():
    X = _load_celeba224(V18["n_train"] + V18["n_val"], seed=0, workers=V18["load_workers"])
    Xtr, Xva = X[:V18["n_train"]], X[V18["n_train"]:]
    specs = (("dncnn", lambda: DnCNN(num_layers=CONFIG["dncnn_num_layers"]), "mse", CONFIG["dncnn_lr"]),
             ("nafnet", lambda: NAFNet(width=CONFIG["nafnet_width"]), "l1", CONFIG["nafnet_lr"]))
    for s in V19["train_seeds"]:
        for arch, mk, lk, lr in specs:
            tag = _v19_tag(arch, s)
            try:
                random.seed(1000 + s); np.random.seed(1000 + s); torch.manual_seed(1000 + s)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(1000 + s)
                print(f"\n[v19] entrainement {arch} graine s{s} (tag {tag})")
                V19_MODELS[f"{arch}_s{s}"] = v18_train_native(tag, mk, lk, lr, Xtr, Xva)
            except Exception as e:
                print(f"!! [v19] {arch} s{s} a echoue : {type(e).__name__}: {e}")
                import traceback; traceback.print_exc()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    del X, Xtr, Xva
    gc.collect()
    return V19_MODELS


def _v19_conds(seed_tag):
    c = {f"clean@{seed_tag}": make_preprocess_fn(False), f"noisy@{seed_tag}": make_preprocess_fn(True),
         f"med3_224@{seed_tag}": make_median_fn(3, lowres=False)}
    for t, G in V19_MODELS.items():
        c[f"n224_{t}@{seed_tag}"] = make_native224_fn(G)
    return c


def _v19_base_names():
    return ["clean", "noisy", "med3_224"] + [f"n224_{t}" for t in V19_MODELS]


def run_v19_eval(kinds=None):
    X, i1, i2, labels, groups = _v18_lfw()
    for kind in (kinds or V19["kinds"]):
        emb_fn, name, indep, info = load_independent_recognizer(kind)
        if emb_fn is None:
            continue
        tag = f"[v19:{kind}]"
        print(f"\n{tag} {name}")
        sname = f"v19_lfw_{kind}.npz"
        store = _store_load(sname, labels)
        base = _store_load(f"v18_main_{kind}.npz", labels)          # reprise des valeurs deja calculees (graine de bruit FROZEN_SEED, modele s1)
        for src, dst in (("clean", "clean"), ("noisy", "noisy"), ("med3_224", "med3_224"),
                         ("n224_dncnn", "n224_dncnn_s1"), ("n224_nafnet", "n224_nafnet_s1")):
            k = f"{dst}@{FROZEN_SEED}"
            if src in base and k not in store:
                store[k] = base[src]
        for ns in V19["noise_seeds"]:
            conds = _v19_conds(ns)
            names = [f"{b}@{ns}" for b in _v19_base_names()]
            v18_eval(emb_fn, conds, names, X, i1, i2, labels, store, lambda: _store_save(sname, store, labels),
                     f"{tag}[bruit {ns}]", seed=ns)
        _store_save(sname, store, labels)
        v19_summarize(store, labels, kind)
        del emb_fn
        gc.collect()


def v19_summarize(store, labels, kind):
    tag = f"[v19:{kind}]"
    rows, crows = [], []
    for ns in V19["noise_seeds"]:
        for b in _v19_base_names():
            k = f"{b}@{ns}"
            if k in store:
                rows.append({"cond": b, "noise_seed": ns, "AUC": fast_auc(store[k], labels)})
        for t in V19_MODELS:
            a, b_ = f"med3_224@{ns}", f"n224_{t}@{ns}"
            if a in store and b_ in store:
                d, lo, hi, p = delong_paired(store[a], store[b_], labels)
                crows.append({"model": t, "noise_seed": ns, "dAUC(med-net)": d, "ci_lo": lo, "ci_hi": hi, "p": p})
    if not rows:
        print(f"{tag} rien a resumer.")
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, f"v19_auc_{kind}.csv"), index=False)
    cdf = pd.DataFrame(crows)
    if len(cdf):
        cdf["p_holm"] = holm_adjust(cdf["p"].values)
        cdf.to_csv(os.path.join(OUT_DIR, f"v19_contrasts_{kind}.csv"), index=False)
    # par architecture : moyenne / ecart-type sur les 3 graines d'entrainement (a graine de bruit fixee), puis sur toutes les cellules
    out = []
    for arch in ("dncnn", "nafnet"):
        per_model = df[df.cond.str.startswith(f"n224_{arch}")].groupby("cond").AUC.mean()      # moyenne sur graines de bruit
        out.append({"arch": arch, "n_train_seeds": len(per_model), "AUC_mean": per_model.mean(),
                    "AUC_sd_train_seeds": per_model.std(ddof=1) if len(per_model) > 1 else np.nan,
                    "AUC_min": df[df.cond.str.startswith(f"n224_{arch}")].AUC.min(),
                    "AUC_max": df[df.cond.str.startswith(f"n224_{arch}")].AUC.max()})
    for c in ("clean", "noisy", "med3_224"):
        s = df[df.cond == c].AUC
        out.append({"arch": c, "n_train_seeds": 0, "AUC_mean": s.mean(), "AUC_sd_train_seeds": np.nan,
                    "AUC_min": s.min(), "AUC_max": s.max()})
    sm = pd.DataFrame(out)
    sm.to_csv(os.path.join(OUT_DIR, f"v19_summary_{kind}.csv"), index=False)
    print(f"\n{tag} AUC LFW (moyenne sur graines ; sd = ecart-type entre graines d'ENTRAINEMENT)\n{sm.round(4).to_string(index=False)}")
    if len(cdf):
        g = cdf.groupby("model")["dAUC(med-net)"].agg(["mean", "min", "max", "count"])
        g["n_net_better_holm"] = cdf[(cdf["dAUC(med-net)"] < 0) & (cdf.p_holm < 0.05)].groupby("model").size()
        g["n_med_better_holm"] = cdf[(cdf["dAUC(med-net)"] > 0) & (cdf.p_holm < 0.05)].groupby("model").size()
        print(f"\n{tag} difference mediane - reseau (negatif = reseau meilleur), par modele, sur {len(V19['noise_seeds'])} graines de bruit\n"
              f"{g.fillna(0).round(4).to_string()}")
