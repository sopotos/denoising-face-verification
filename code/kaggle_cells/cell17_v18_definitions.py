# %% CELL 17 — [v18] DEFINITIONS (aucune execution ici) — reponse a un reviewer rigoureux
# =============================================================================
# A. Debruiteurs DnCNN / NAFNet entraines et appliques en RESOLUTION NATIVE 224 px (plus d'aller-retour 64 px)
# B. Decomposition du bruit (gaussien / sel-poivre / strie seuls) + bruits JAMAIS vus a l'entrainement
# C. Grille classique REGLEE SUR UN JEU DE VALIDATION (VGGFace2 val, identites disjointes de LFW), pas sur LFW
# D. Troisieme reconnaisseur fige, d'une autre famille : ArcFace IResNet-100 (glintr100, dossier antelopev2)
# Reutilise (definis dans les cellules precedentes) : add_mixed_noise, DnCNN, NAFNet, embed_all, make_*_fn, median_filter,
#   make_classical_fn, fast_auc, delong_paired, make_cluster_boot_idx, cluster_boot_diff, holm_adjust, tar_at_far,
#   load_lfw_uint8, normalize_lfw_pairs, find_lfw_image_root, _denoiser_registry, load_independent_recognizer,
#   _eer, _find_bin, _download_bin, load_bin_pairs, _walk_limited, resolve_ckpt_path, run_batch_with_oom_guard.
# =============================================================================
import os, io, time, json, random, gc, subprocess, sys, csv as _csv, contextlib as _ctxl
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

V18 = dict(
    # --- A : entrainement a 224 px (images CelebA 224x224, patches 128x128 tires apres bruitage de l'image entiere) ---
    n_train=36000, n_val=1000, epochs=16, patience=4, batch=32, crop=128, load_workers=32,
    # --- evaluation ---
    bs=128, boot=1000,
    main_kinds=("vggface2", "casia", "arcface_r100"),
    decomp_kinds=("vggface2", "arcface_r100"),
    heldout_noises=("gauss", "sp", "stripe", "speckle", "poisson", "jpeg", "gauss25"),
    grid_kinds=("vggface2", "arcface_r100"), val_pairs_per_class=3000,
    ext_sets=("cfp_fp", "agedb_30", "cplfw", "talfw"), ext_kinds=("vggface2", "arcface_r100"),
)
V18_NATIVE = {}          # tag -> debruiteur entraine a 224 px (rempli par v18_train_native)

# ----------------------------------------------------------------------------------------------
# Modeles de bruit (images en [-1,1], (B,3,H,W)). 'mixed' = bruit d'origine (jamais modifie).
# Les amplitudes lisent les variables globales NOISE_* a l'appel : elles respectent noise_severity().
# ----------------------------------------------------------------------------------------------
if "_ORIG_ADD_MIXED_NOISE" not in globals():
    _ORIG_ADD_MIXED_NOISE = add_mixed_noise


def _n_gauss(x, std=None):
    std = NOISE_GAUSSIAN_STD if std is None else std
    return torch.clamp(x + torch.randn_like(x) * std, -1, 1)


def _n_sp(x):
    half = NOISE_SALT_PEPPER_FRAC / 2
    r = torch.rand_like(x)
    x = torch.where(r < half, torch.full_like(x, -1.0), x)
    return torch.where(r > 1 - half, torch.full_like(x, 1.0), x)


def _n_stripe(x):
    B, C, H, W = x.shape
    s = torch.sin(torch.linspace(0, NOISE_STRIPE_FREQ, W, device=x.device)).view(1, 1, 1, W)
    return torch.clamp(x + NOISE_STRIPE_AMPLITUDE * s, -1, 1)


def _n_speckle(x, std=0.25):
    x01 = (x + 1) / 2
    return torch.clamp(x01 * (1 + torch.randn_like(x01) * std), 0, 1) * 2 - 1


def _n_poisson(x, peak=30.0):
    x01 = torch.clamp((x + 1) / 2, 0, 1)
    return torch.clamp(torch.poisson(x01 * peak) / peak, 0, 1) * 2 - 1


def _n_jpeg(x, quality=10):
    xs = ((x.detach().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    out = np.empty_like(xs)
    for i in range(len(xs)):
        buf = io.BytesIO()
        Image.fromarray(xs[i]).save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        out[i] = np.asarray(Image.open(buf).convert("RGB"))
    return torch.from_numpy(out).permute(0, 3, 1, 2).float().to(x.device) / 127.5 - 1.0


NOISE_MODELS = {
    "mixed": _ORIG_ADD_MIXED_NOISE,
    "gauss": _n_gauss, "sp": _n_sp, "stripe": _n_stripe,                       # composantes du bruit mixte, seules
    "speckle": _n_speckle, "poisson": _n_poisson, "jpeg": _n_jpeg,              # jamais vus a l'entrainement
    "gauss25": lambda x: _n_gauss(x, 0.25),                                      # gaussien plus fort (hors distribution)
}


@_ctxl.contextmanager
def use_noise_model(name):
    """Remplace TEMPORAIREMENT add_mixed_noise (appele par toutes les fonctions make_*_fn via les globales)."""
    old = globals()["add_mixed_noise"]
    globals()["add_mixed_noise"] = NOISE_MODELS[name]
    try:
        yield
    finally:
        globals()["add_mixed_noise"] = old


# ----------------------------------------------------------------------------------------------
# A. Entrainement / application a 224 px
# ----------------------------------------------------------------------------------------------
def _load_celeba224(n_total, seed=0, workers=32):
    from torchvision.transforms import Compose, Resize, CenterCrop
    from concurrent.futures import ThreadPoolExecutor
    files = sorted(f for f in os.listdir(CELEBA_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    idx = np.random.default_rng(seed).permutation(len(files))[:n_total]
    tf = Compose([Resize(224), CenterCrop(224)])
    out = torch.empty((len(idx), 3, 224, 224), dtype=torch.uint8)
    t0 = time.time()

    def _one(k):
        with open(os.path.join(CELEBA_DIR, files[idx[k]]), "rb") as fh:
            img = Image.open(io.BytesIO(fh.read())).convert("RGB")
        out[k] = torch.from_numpy(np.asarray(tf(img), dtype=np.uint8).copy()).permute(2, 0, 1)

    with ThreadPoolExecutor(workers) as ex:
        for k, _ in enumerate(ex.map(_one, range(len(idx)))):
            if (k + 1) % 10000 == 0:
                print(f"  [v18] CelebA 224 : {k+1}/{len(idx)} ({time.time()-t0:.0f}s)")
    print(f"[v18] CelebA 224 pret : {len(idx)} images, {out.numel()/1e9:.2f} Go, {time.time()-t0:.0f}s")
    return out


def _psnr_t(out, ref):
    mse = ((out.float() - ref.float()) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return (10 * torch.log10(4.0 / mse)).mean().item()          # plage de donnees = 2 ([-1,1])


def _den_chunks(G, x, chunk=32):
    return torch.cat([G(x[i:i + chunk]) for i in range(0, len(x), chunk)])


def _val_psnr(G, Xv, ref_only=False):
    """PSNR (dB) sur les images de validation 224 px, bruit fixe (graine 1234)."""
    tot, n = 0.0, 0
    if isinstance(G, nn.Module):
        G.eval()
    with torch.no_grad():
        for b in range(0, len(Xv), 32):
            clean = Xv[b:b + 32].to(device).float().div(127.5).sub(1)
            torch.manual_seed(1234 + b)
            noisy = add_mixed_noise(clean)
            out = noisy if G is None else (median_filter(noisy, 3) if G == "median" else _den_chunks(G, noisy))
            tot += _psnr_t(out, clean) * len(clean); n += len(clean)
    return tot / max(n, 1)


def v18_train_native(tag, make_model, loss_kind, lr, Xtr, Xva):
    ck_best, ck_done = f"{tag}224_best.pth", f"{tag}224_done.json"
    G = make_model().to(device)
    p_best, p_done = resolve_ckpt_path(ck_best), resolve_ckpt_path(ck_done)
    if p_best:
        G.load_state_dict(torch.load(p_best, map_location=device))
    if p_best and p_done:
        print(f"[v18:{tag}224] entrainement deja termine -> poids charges ({p_best}).")
        return G.eval()
    opt = torch.optim.Adam(G.parameters(), lr=lr)
    scaler = make_scaler()
    lossf = nn.MSELoss() if loss_kind == "mse" else nn.L1Loss()
    bs, crop = V18["batch"], V18["crop"]
    best = _val_psnr(G, Xva) if p_best else -1.0
    print(f"[v18:{tag}224] PSNR val : bruit {_val_psnr(None, Xva):.2f} dB | median 3x3 {_val_psnr('median', Xva):.2f} dB"
          + (f" | reprise {best:.2f} dB" if p_best else ""))
    bad, hist, finished = 0, [], True
    for ep in range(V18["epochs"]):
        if time_budget_exceeded():
            print(f"[v18:{tag}224] budget de session atteint -> arret propre (relancer pour reprendre depuis le meilleur modele).")
            finished = False
            break
        G.train(); t0 = time.time(); tot, nb = 0.0, 0
        perm = torch.randperm(len(Xtr))
        for b in range(0, len(perm) - bs + 1, bs):
            clean = Xtr[perm[b:b + bs]].to(device, non_blocking=True).float().div_(127.5).sub_(1.0)

            def step():
                noisy = add_mixed_noise(clean)                         # bruit sur l'image ENTIERE (strie globale correcte)
                i, j = random.randint(0, 224 - crop), random.randint(0, 224 - crop)
                nc, cc = noisy[:, :, i:i + crop, j:j + crop], clean[:, :, i:i + crop, j:j + crop]
                opt.zero_grad()
                with amp_ctx():
                    out = G(nc)
                loss = lossf(out.float(), cc)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                return loss.item()

            ok, lv = run_batch_with_oom_guard(CONFIG, step, opt.zero_grad)
            if ok:
                tot += lv; nb += 1
        G.eval()
        vp = _val_psnr(G, Xva)
        hist.append({"epoch": ep + 1, "loss": tot / max(nb, 1), "val_psnr": vp})
        print(f"[v18:{tag}224] epoch {ep+1}/{V18['epochs']} ({time.time()-t0:.0f}s) | loss {tot/max(nb,1):.4f} | PSNR val {vp:.2f} dB")
        if vp > best:
            best, bad = vp, 0
            torch.save(G.state_dict(), os.path.join(OUT_DIR, ck_best))
        else:
            bad += 1
            if bad >= V18["patience"]:
                print(f"[v18:{tag}224] arret anticipe (patience {V18['patience']}).")
                break
    if finished:
        save_json_safe({"history": hist, "best_psnr": best}, os.path.join(OUT_DIR, ck_done))
    pb = resolve_ckpt_path(ck_best)
    if pb:
        G.load_state_dict(torch.load(pb, map_location=device))
    return G.eval()


def v18_train_all():
    """Entraine DnCNN et NAFNet a 224 px (memes reglages que les versions 64 px : MSE/lr DnCNN, L1/lr NAFNet)."""
    global V18_NATIVE
    X = _load_celeba224(V18["n_train"] + V18["n_val"], seed=0, workers=V18["load_workers"])
    Xtr, Xva = X[:V18["n_train"]], X[V18["n_train"]:]
    for tag, mk, lk, lr in (
        ("dncnn", lambda: DnCNN(num_layers=CONFIG["dncnn_num_layers"]), "mse", CONFIG["dncnn_lr"]),
        ("nafnet", lambda: NAFNet(width=CONFIG["nafnet_width"]), "l1", CONFIG["nafnet_lr"]),
    ):
        try:
            V18_NATIVE[tag] = v18_train_native(tag, mk, lk, lr, Xtr, Xva)
        except Exception as e:
            print(f"!! [v18] entrainement {tag}224 a echoue : {type(e).__name__}: {e}")
            import traceback; traceback.print_exc()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    del X, Xtr, Xva
    gc.collect()
    return V18_NATIVE


def make_native224_fn(denoiser):
    """Bruit a 224 px, debruitage DIRECT a 224 px (aucun aller-retour 64 px)."""
    def fn(imgs):
        x = add_mixed_noise(imgs)
        with torch.no_grad():
            return _den_chunks(denoiser, x)
    return fn


# ----------------------------------------------------------------------------------------------
# D. ArcFace IResNet-100 fige (glintr100 / w600k_r50 des modeles InsightFace deja attaches)
# ----------------------------------------------------------------------------------------------
def _find_onnx(names=("glintr100.onnx", "w600k_r50.onnx")):
    for cur, files in _walk_limited("/kaggle/input"):
        for n in names:
            if n in files:
                return os.path.join(cur, n)
    return None


def _load_arcface_r100():
    """ArcFace fige. GPU obligatoire : onnx2torch (modele charge en memoire, copie locale du .onnx) ;
    onnxruntime n'est accepte que si le fournisseur CUDA est REELLEMENT actif (sinon ~100 min par condition sur CPU)."""
    import shutil
    path = _find_onnx()
    info = {"kind": "arcface_r100", "weights": path}
    if path is None:
        print("[frozen:arcface_r100] aucun glintr100.onnx / w600k_r50.onnx trouve sous /kaggle/input -> saute.")
        return None, "ArcFace IResNet (InsightFace)", False, info
    label = f"ArcFace IResNet ({os.path.basename(path)}, InsightFace)"
    if str(path).startswith("/kaggle/input"):                       # /kaggle/input est en lecture seule
        loc = os.path.join(OUT_DIR, os.path.basename(path))
        if not os.path.exists(loc):
            shutil.copy(path, loc)
        path = loc
    ref = None                                                      # reference CPU (onnxruntime) pour verifier la conversion
    def _ref_embed(a):
        nonlocal ref
        import onnxruntime as ort
        if ref is None:
            ref = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        n_ = ref.get_inputs()[0].name
        return np.concatenate([ref.run(None, {n_: a[i:i + 1]})[0] for i in range(len(a))])
    net = None
    try:
        try:
            import onnx, onnx2torch  # noqa: F401
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnx2torch", "onnxruntime"])
            import onnx, onnx2torch  # noqa: F401
        from onnx2torch import convert
        m = convert(onnx.load(path)).eval().to(device)
        for _p in m.parameters():
            _p.requires_grad_(False)
        with torch.no_grad():
            xt = torch.rand(3, 3, 112, 112) * 2 - 1
            t = m(xt.to(device)).float().cpu()
        if tuple(t.shape) != (3, 512):
            raise RuntimeError(f"sortie inattendue {tuple(t.shape)}")
        try:                                                        # controle de conversion : cosinus torch vs onnxruntime-CPU
            r = torch.from_numpy(_ref_embed(xt.numpy()))
            cos = F.cosine_similarity(t, r, dim=1).min().item()
            info["cos_vs_onnxruntime"] = round(cos, 5)
            print(f"[frozen:arcface_r100] controle de conversion : cosinus min torch/onnxruntime = {cos:.5f}")
            if cos < 0.99:
                raise RuntimeError("conversion onnx2torch non fidele (cos < 0.99)")
        except ImportError:
            pass
        net = m
        info["backend"] = "onnx2torch"
    except Exception as e:
        print(f"[frozen:arcface_r100] onnx2torch indisponible ({type(e).__name__}: {str(e)[:160]}) -> onnxruntime GPU ?")
    if net is not None:
        def emb_fn(y):
            y = F.interpolate(y, size=(112, 112), mode="bilinear", align_corners=False, antialias=True)
            return F.normalize(net(y).float(), dim=1)
        print(f"[frozen:arcface_r100] {label} charge via onnx2torch ({device}).")
        return emb_fn, label, True, info
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        if "CUDAExecutionProvider" not in sess.get_providers():
            print(f"[frozen:arcface_r100] onnxruntime sans GPU (fournisseurs actifs : {sess.get_providers()}) -> trop lent "
                  "(~100 min par condition) -> ArcFace saute.")
            return None, label, False, info
        iname = sess.get_inputs()[0].name
        fixed_bs = isinstance(sess.get_inputs()[0].shape[0], int)
        info["backend"] = "onnxruntime:CUDA"

        def emb_fn(y):
            y = F.interpolate(y, size=(112, 112), mode="bilinear", align_corners=False, antialias=True)
            a = y.detach().float().cpu().numpy()
            if fixed_bs:
                o = np.concatenate([sess.run(None, {iname: a[i:i + 1]})[0] for i in range(len(a))])
            else:
                o = sess.run(None, {iname: a})[0]
            return F.normalize(torch.from_numpy(o).float().to(y.device), dim=1)
        print(f"[frozen:arcface_r100] {label} charge via onnxruntime (CUDA).")
        return emb_fn, label, True, info
    except Exception as e:
        print(f"[frozen:arcface_r100] indisponible ({type(e).__name__}: {str(e)[:150]}) -> saute.")
        return None, label, False, info


if "_load_indep_orig" not in globals():
    _load_indep_orig = load_independent_recognizer


def load_independent_recognizer(kind="vggface2"):          # noqa: F811 (enveloppe : ajoute 'arcface_r100')
    if kind == "arcface_r100":
        r = _load_arcface_r100()
        if r[0] is not None:                                          # garde-fou : 128 images doivent passer en < 12 s
            t0 = time.time()
            with torch.no_grad():
                r[0](torch.rand(128, 3, 224, 224, device=device) * 2 - 1)
            dt = time.time() - t0
            print(f"[frozen:arcface_r100] vitesse : 128 images en {dt:.1f} s")
            if dt > 12:
                print("[frozen:arcface_r100] trop lent (CPU ?) -> saute pour ne pas epuiser le budget.")
                return None, r[1], False, r[3]
        return r
    return _load_indep_orig(kind)


# ----------------------------------------------------------------------------------------------
# Evaluation generique : conditions -> similarites par paire -> AUC / TAR / EER + contrastes apparies
# ----------------------------------------------------------------------------------------------
def v18_conditions(tags=("dncnn", "nafnet", "proposed", "dncnn_id", "restormer_id", "v3_id")):
    reg = _denoiser_registry()
    for G in reg.values():
        try:
            G.eval()
        except Exception:
            pass
    C = {"clean": make_preprocess_fn(False), "noisy": make_preprocess_fn(True),
         "med3_224": make_median_fn(3, lowres=False)}
    for t in tags:
        if t in reg:
            C[f"rt_{t}"] = make_preprocess_fn(True, reg[t], True)             # aller-retour 64 px (versions precedentes)
    for t, G in V18_NATIVE.items():
        C[f"n224_{t}"] = make_native224_fn(G)                                  # NOUVEAU : 224 px natif
    C["lr_noisy"] = make_lowres_fn(None, use_noise=True)
    C["lr_median3"] = make_median_fn(3, lowres=True)
    for t in tags:
        if t in reg:
            C[f"lr_{t}"] = make_lowres_fn(reg[t], use_noise=True)
    return C


def _store_path(name):
    return os.path.join(OUT_DIR, name)


def _store_load(name, labels):
    p = resolve_ckpt_path(name)
    if p:
        try:
            d = np.load(p, allow_pickle=False)
            if "__labels__" in d.files and len(d["__labels__"]) == len(labels) and np.array_equal(d["__labels__"], labels):
                return {k: d[k] for k in d.files if not k.startswith("__")}
        except Exception as e:
            print(f"  (sauvegarde {name} illisible : {e} -> recalcul)")
    return {}


def _store_save(name, store, labels):
    np.savez_compressed(_store_path(name), __labels__=labels, **store)


def v18_eval(emb_fn, conds, names, X, i1, i2, labels, store, save, tag, bs=None, seed=None):
    bs = bs or V18["bs"]
    seed = FROZEN_SEED if seed is None else seed
    for name in names:
        if name not in conds or name in store:
            continue
        if time_budget_exceeded():
            print(f"{tag} budget de session atteint -> arret propre.")
            break
        t0 = time.time()
        try:
            E = embed_all(emb_fn, conds[name], X, 1.0, bs, seed=seed).float()
            s = (E[i1] * E[i2]).sum(1).numpy().astype(np.float32)
        except Exception as e:
            print(f"{tag} {name} a echoue : {type(e).__name__}: {str(e)[:120]}")
            continue
        store[name] = s
        save()
        print(f"{tag} {name:16s} AUC {fast_auc(s, labels):.4f} | {time.time()-t0:.0f}s")
    return store


def v18_table(store, labels, names=None):
    rows = []
    for c in (names or list(store)):
        if c not in store:
            continue
        s = store[c]
        a, lo, hi = delong_auc_ci(s, labels)
        rows.append({"condition": c, "AUC": round(a, 4), "AUC_lo": round(lo, 4), "AUC_hi": round(hi, 4),
                     "TAR@FAR1%": round(tar_at_far(s, labels, 0.01), 4), "EER_%": round(100 * _eer(s, labels), 2)})
    return pd.DataFrame(rows)


def v18_contrasts(store, labels, pairs, groups=None, B=None):
    """Differences d'AUC appariees (A-B) : DeLong + (si groupes) IC bootstrap par identite ; Holm sur la famille."""
    pairs = [(a, b) for a, b in pairs if a in store and b in store]
    if not pairs:
        return pd.DataFrame()
    boots = make_cluster_boot_idx(groups, B or V18["boot"], seed=7) if groups is not None else None
    rows = []
    for a, b in pairs:
        d, lo, hi, p = delong_paired(store[a], store[b], labels)
        r = {"A": a, "B": b, "dAUC(A-B)": round(d, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "p_delong": p}
        if boots is not None:
            clo, chi = cluster_boot_diff(store[a], store[b], labels, boots)
            r.update({"cluster_ci_lo": round(clo, 4), "cluster_ci_hi": round(chi, 4)})
        rows.append(r)
    df = pd.DataFrame(rows)
    df["p_holm"] = holm_adjust(df["p_delong"].values)
    if boots is not None:
        df["robust"] = (df["p_holm"] < 0.05) & ((df["cluster_ci_lo"] > 0) | (df["cluster_ci_hi"] < 0))
    else:
        df["signif_holm05"] = df["p_holm"] < 0.05
    return df


MAIN_NAMES = ["clean", "noisy", "med3_224", "rt_dncnn", "rt_nafnet", "rt_proposed", "rt_dncnn_id", "rt_restormer_id",
              "rt_v3_id", "n224_dncnn", "n224_nafnet", "lr_noisy", "lr_median3", "lr_dncnn", "lr_nafnet", "lr_proposed",
              "lr_dncnn_id", "lr_restormer_id", "lr_v3_id"]
MAIN_CONTRASTS = [("med3_224", "n224_dncnn"), ("med3_224", "n224_nafnet"), ("med3_224", "rt_dncnn"),
                  ("med3_224", "rt_nafnet"), ("n224_dncnn", "rt_dncnn"), ("n224_nafnet", "rt_nafnet"),
                  ("med3_224", "noisy"), ("n224_dncnn", "noisy"), ("n224_nafnet", "noisy"),
                  ("lr_dncnn", "lr_median3"), ("lr_nafnet", "lr_median3"), ("lr_proposed", "lr_median3")]

_V18_LFW = {}


def _v18_lfw():
    if "d" not in _V18_LFW:
        pairs = normalize_lfw_pairs(pd.read_csv(os.path.join(LFW_ROOT, "pairs.csv")))
        X, i1, i2, labels, groups = load_lfw_uint8(pairs, find_lfw_image_root(LFW_ROOT))
        _V18_LFW["d"] = (X, i1, i2, labels, groups)
    return _V18_LFW["d"]


def run_v18_main(kinds=None):
    """LFW, bruit mixte d'origine : 224 natif vs aller-retour 64 px vs median, et 64 px ; 3 reconnaisseurs."""
    X, i1, i2, labels, groups = _v18_lfw()
    for kind in (kinds or V18["main_kinds"]):
        emb_fn, name, indep, info = load_independent_recognizer(kind)
        if emb_fn is None:
            continue
        tag = f"[v18:main:{kind}]"
        print(f"\n{tag} {name}")
        sname = f"v18_main_{kind}.npz"
        store = _store_load(sname, labels)
        v18_eval(emb_fn, v18_conditions(), MAIN_NAMES, X, i1, i2, labels, store,
                 lambda: _store_save(sname, store, labels), tag)
        df = v18_table(store, labels, MAIN_NAMES)
        df.to_csv(os.path.join(OUT_DIR, f"v18_main_{kind}.csv"), index=False)
        print(f"\n{tag} AUC / TAR@FAR1% / EER (LFW, 6000 paires, severite 1)\n{df.to_string(index=False)}")
        cdf = v18_contrasts(store, labels, MAIN_CONTRASTS, groups=groups)
        cdf.to_csv(os.path.join(OUT_DIR, f"v18_main_{kind}_contrasts.csv"), index=False)
        print(f"\n{tag} contrastes apparies (A-B ; DeLong + bootstrap par identite ; Holm)\n{cdf.to_string(index=False)}")
        del emb_fn
        gc.collect()


# ----------------------------------------------------------------------------------------------
# B. Decomposition du bruit et bruits hors distribution
# ----------------------------------------------------------------------------------------------
DECOMP_NAMES = ["noisy", "med3_224", "rt_dncnn", "rt_nafnet", "rt_proposed", "n224_dncnn", "n224_nafnet",
                "lr_noisy", "lr_median3", "lr_dncnn", "lr_nafnet", "lr_proposed"]
DECOMP_CONTRASTS = [("med3_224", "n224_dncnn"), ("med3_224", "n224_nafnet"), ("med3_224", "rt_dncnn"),
                    ("lr_dncnn", "lr_median3"), ("lr_nafnet", "lr_median3")]


def run_v18_decomposition(kinds=None, models=None):
    X, i1, i2, labels, groups = _v18_lfw()
    for kind in (kinds or V18["decomp_kinds"]):
        emb_fn, name, indep, info = load_independent_recognizer(kind)
        if emb_fn is None:
            continue
        tag = f"[v18:bruit:{kind}]"
        print(f"\n{tag} {name}")
        sname = f"v18_decomp_{kind}.npz"
        store = _store_load(sname, labels)
        rows, crow = [], []
        for nm in (models or V18["heldout_noises"]):
            with use_noise_model(nm):
                conds = v18_conditions()
                sub = {}
                keyed = {f"{nm}|{c}": c for c in DECOMP_NAMES}
                for k, c in keyed.items():
                    if k in store:
                        sub[c] = store[k]
                tmp = dict(sub)

                def _save():
                    for c_, s_ in tmp.items():
                        store[f"{nm}|{c_}"] = s_
                    _store_save(sname, store, labels)
                v18_eval(emb_fn, conds, DECOMP_NAMES, X, i1, i2, labels, tmp, _save, f"{tag}[{nm}]")
            for c in DECOMP_NAMES:
                if c in tmp:
                    s = tmp[c]
                    a, lo, hi = delong_auc_ci(s, labels)
                    rows.append({"noise": nm, "condition": c, "AUC": round(a, 4), "AUC_lo": round(lo, 4), "AUC_hi": round(hi, 4),
                                 "TAR@FAR1%": round(tar_at_far(s, labels, 0.01), 4), "EER_%": round(100 * _eer(s, labels), 2)})
            cdf = v18_contrasts(tmp, labels, DECOMP_CONTRASTS, groups=None)
            if len(cdf):
                cdf.insert(0, "noise", nm)
                crow.append(cdf)
        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(os.path.join(OUT_DIR, f"v18_decomposition_{kind}.csv"), index=False)
            wide = df.pivot(index="condition", columns="noise", values="AUC").reindex(DECOMP_NAMES)
            print(f"\n{tag} AUC par modele de bruit (LFW, 224 px ou 64 px, severite 1)\n{wide.to_string()}")
        if crow:
            c = pd.concat(crow)
            c.to_csv(os.path.join(OUT_DIR, f"v18_decomposition_{kind}_contrasts.csv"), index=False)
            print(f"\n{tag} contrastes apparies (DeLong, Holm par modele de bruit)\n{c.to_string(index=False)}")
        del emb_fn
        gc.collect()


# ----------------------------------------------------------------------------------------------
# C. Grille classique reglee sur VALIDATION (VGGFace2 val : identites disjointes de LFW)
# ----------------------------------------------------------------------------------------------
GRID224 = {"g224_med3": (3, 0.0, 0, False), "g224_med3_g07": (3, 0.7, 0, False), "g224_med5": (5, 0.0, 0, False)}
GRIDLR = {"glr_med3": (3, 0.0, 0, True), "glr_med3_g07": (3, 0.7, 0, True), "glr_med3_g10": (3, 1.0, 0, True),
          "glr_med5": (5, 0.0, 0, True), "glr_med5_g07": (5, 0.7, 0, True),
          "glr_med3_nlm6": (3, 0.0, 6, True), "glr_med3_nlm12": (3, 0.0, 12, True)}


def _build_val_pairs(root, n_per_class, seed=5):
    from torchvision.datasets import ImageFolder
    ds = ImageFolder(root)
    by = {}
    for p, c in ds.samples:
        by.setdefault(c, []).append(p)
    ids = [c for c in by if len(by[c]) >= 2]
    rng = np.random.default_rng(seed)
    pairs = []
    for _ in range(n_per_class):
        c = ids[rng.integers(len(ids))]
        a, b = rng.choice(len(by[c]), 2, replace=False)
        pairs.append((by[c][a], by[c][b], 1, c))
    for _ in range(n_per_class):
        c1, c2 = rng.choice(len(ids), 2, replace=False)
        pairs.append((by[ids[c1]][rng.integers(len(by[ids[c1]]))], by[ids[c2]][rng.integers(len(by[ids[c2]]))], 0, ids[c1]))
    uniq = {}
    for p1, p2, _, _ in pairs:
        for p in (p1, p2):
            uniq.setdefault(p, len(uniq))
    arr = np.zeros((len(uniq), 224, 224, 3), np.uint8)
    for p, k in uniq.items():
        arr[k] = np.asarray(Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR))
    X = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
    i1 = np.array([uniq[p[0]] for p in pairs]); i2 = np.array([uniq[p[1]] for p in pairs])
    y = np.array([p[2] for p in pairs])
    print(f"[v18] paires de validation VGGFace2 : {len(y)} paires ({int(y.sum())} positives), {len(uniq)} images, "
          f"{len(set(p[3] for p in pairs))} identites")
    return X, i1, i2, y


def run_v18_grid_validation(kinds=None):
    try:
        import cv2  # noqa: F401
        has_cv2 = True
    except Exception:
        has_cv2 = False
    grid = {**GRID224, **GRIDLR}
    if not has_cv2:
        grid = {k: v for k, v in grid.items() if not v[2]}
    Xv, v1, v2, yv = _build_val_pairs(VGGFACE2_VAL, V18["val_pairs_per_class"])
    X, i1, i2, labels, groups = _v18_lfw()
    conds = {n: make_classical_fn(k, s, h, lowres=lw) for n, (k, s, h, lw) in grid.items()}
    for kind in (kinds or V18["grid_kinds"]):
        emb_fn, name, indep, info = load_independent_recognizer(kind)
        if emb_fn is None:
            continue
        tag = f"[v18:grille:{kind}]"
        print(f"\n{tag} {name}")
        sv, sl = f"v18_grid_val_{kind}.npz", f"v18_grid_lfw_{kind}.npz"
        stv, stl = _store_load(sv, yv), _store_load(sl, labels)
        v18_eval(emb_fn, conds, list(grid), Xv, v1, v2, yv, stv, lambda: _store_save(sv, stv, yv), tag + "[val]")
        v18_eval(emb_fn, conds, list(grid), X, i1, i2, labels, stl, lambda: _store_save(sl, stl, labels), tag + "[lfw]")
        rows = []
        for n in grid:
            if n in stv and n in stl:
                rows.append({"config": n, "scenario": "224" if n.startswith("g224") else "64",
                             "AUC_val": round(fast_auc(stv[n], yv), 4), "AUC_lfw": round(fast_auc(stl[n], labels), 4)})
        df = pd.DataFrame(rows)
        if df.empty:
            print(f"{tag} aucune configuration evaluee -> saute.")
            continue
        df["selected_by_val"] = False
        df["best_on_lfw"] = False
        for sc, g in list(df.groupby("scenario")):
            df.loc[g.index, "selected_by_val"] = (g["AUC_val"] == g["AUC_val"].max()).values
            df.loc[g.index, "best_on_lfw"] = (g["AUC_lfw"] == g["AUC_lfw"].max()).values
        df.to_csv(os.path.join(OUT_DIR, f"v18_grid_validation_{kind}.csv"), index=False)
        print(f"\n{tag} grille classique : AUC sur validation (reglage) et sur LFW (test)\n{df.to_string(index=False)}")
        for sc, g in df.groupby("scenario"):
            s_, t_ = g[g.selected_by_val].iloc[0], g[g.best_on_lfw].iloc[0]
            print(f"{tag} {sc} px : choisi sur validation = {s_['config']} (AUC LFW {s_['AUC_lfw']}) | "
                  f"meilleur sur LFW = {t_['config']} (AUC LFW {t_['AUC_lfw']}) | meme choix : {s_['config'] == t_['config']}")
        del emb_fn
        gc.collect()


# ----------------------------------------------------------------------------------------------
# Benchmarks externes (format .bin InsightFace) avec les nouvelles conditions et 2 reconnaisseurs
# ----------------------------------------------------------------------------------------------
EXT_NAMES = ["clean", "noisy", "med3_224", "rt_dncnn", "rt_nafnet", "rt_proposed", "n224_dncnn", "n224_nafnet",
             "lr_noisy", "lr_median3", "lr_dncnn", "lr_nafnet", "lr_proposed"]


def run_v18_external(datasets=None, kinds=None):
    for ds in (datasets or V18["ext_sets"]):
        try:
            found = _find_bin(ds) or _download_bin(ds)
            if not found:
                print(f"[v18:ext] {ds}.bin introuvable -> saute.")
                continue
            X, y = load_bin_pairs(found[0])
            n = len(y)
            i1, i2 = np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)
            rows, crow = [], []
            for kind in (kinds or V18["ext_kinds"]):
                emb_fn, name, indep, info = load_independent_recognizer(kind)
                if emb_fn is None:
                    continue
                tag = f"[v18:ext:{ds}:{kind}]"
                sname = f"v18_ext_{ds}_{kind}.npz"
                store = _store_load(sname, y)
                v18_eval(emb_fn, v18_conditions(), EXT_NAMES, X, i1, i2, y, store, lambda: _store_save(sname, store, y), tag)
                t = v18_table(store, y, EXT_NAMES)
                t.insert(0, "recognizer", kind); t.insert(0, "dataset", ds)
                rows.append(t)
                c = v18_contrasts(store, y, MAIN_CONTRASTS, groups=None)
                if len(c):
                    c.insert(0, "recognizer", kind); c.insert(0, "dataset", ds)
                    crow.append(c)
                del emb_fn
                gc.collect()
            if rows:
                pd.concat(rows).to_csv(os.path.join(OUT_DIR, f"v18_external_{ds}.csv"), index=False)
                print(f"\n[v18:ext:{ds}]\n{pd.concat(rows).to_string(index=False)}")
            if crow:
                pd.concat(crow).to_csv(os.path.join(OUT_DIR, f"v18_external_{ds}_contrasts.csv"), index=False)
        except Exception as e:
            print(f"!! [v18:ext] {ds} a echoue : {type(e).__name__}: {e}")
