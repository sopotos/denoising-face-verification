# %% CELL 15 — [v17] definitions (aucune execution)
# =============================================================================
# CELLS 12-13 (a coller APRES le pipeline v14, meme session : les debruiteurs sont en memoire)
#   CELL 12 : cout de calcul (parametres, FLOPs, ms/image GPU et CPU, puissance GPU) -> computational_cost.csv
#   CELL 13 : 2e jeu public (CFP-FP, AgeDB-30 au format insightface .bin) -> external_*.csv
# Reutilise : _denoiser_registry, make_*_fn, median_filter, embed_all, load_independent_recognizer,
#             delong_paired, fast_auc, tar_at_far, lfw_10fold_acc, device, OUT_DIR, CONFIG.
# =============================================================================
import os, io, time, pickle, glob as _g, csv as _csv
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image

def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

# ------------------------------ CELL 12 : cout de calcul ------------------------------
def _count_params(m):
    return sum(p.numel() for p in m.parameters())

def _flops(fn, x):
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            fn(x)
        return fc.get_total_flops()
    except Exception:
        return float("nan")

def _time_ms_per_img(fn, x, dev, reps=20, warm=5):
    dev = torch.device(dev)   # le pipeline definit device comme une chaine ("cuda")
    x = x.to(dev)
    with torch.no_grad():
        for _ in range(warm):
            fn(x)
        if dev.type == "cuda": torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            fn(x)
        if dev.type == "cuda": torch.cuda.synchronize()
    return (time.perf_counter() - t) / (reps * len(x)) * 1000.0

def _gpu_power_w(fn, x, seconds=6.0):
    """Puissance GPU moyenne (W) pendant une boucle d'inference ; nan si pynvml absent."""
    try:
        import pynvml, threading
        pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
        vals, stop = [], threading.Event()
        def poll():
            while not stop.is_set():
                vals.append(pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0); time.sleep(0.1)
        th = threading.Thread(target=poll); th.start()
        t0 = time.time(); x = x.to(device)
        with torch.no_grad():
            while time.time() - t0 < seconds:
                fn(x)
            torch.cuda.synchronize()
        stop.set(); th.join()
        return float(np.mean(vals)) if vals else float("nan")
    except Exception:
        return float("nan")

def run_cost(tags=("dncnn", "dncnn_id", "nafnet", "restormer_id", "v3_id", "proposed", "baseline"), res=None, bs=64):
    res = res or CONFIG["denoiser_native_res"]
    reg = _denoiser_registry()
    cpu = torch.device("cpu"); rows = []
    x64 = torch.randn(bs, 3, res, res); x224 = torch.randn(bs, 3, 224, 224)
    names = {"baseline": "pix2pix", "proposed": "GAN (proposed)", "dncnn": "DnCNN", "dncnn_id": "DnCNN + id",
             "nafnet": "NAFNet", "restormer_id": "Restormer + id", "v3_id": "v3 + id"}
    def row(label, params, fl, fn_gpu, fn_cpu, x_in, note):
        g = _time_ms_per_img(fn_gpu, x_in, device, reps=20) if torch.cuda.is_available() else float("nan")
        c = _time_ms_per_img(fn_cpu, x_in[:8], cpu, reps=5, warm=2)
        w = _gpu_power_w(fn_gpu, x_in) if torch.cuda.is_available() else float("nan")
        rows.append([label, params, fl / 1e9 if fl == fl else float("nan"), round(g, 3), round(c, 2), round(w, 1), note])
        print(rows[-1])
    # filtre median (aucun parametre)
    row("Median 3x3 @224", 0, float("nan"), lambda t: median_filter(t, 3), lambda t: median_filter(t, 3), x224, "classical, 224 px")
    row("Median 3x3 @64", 0, float("nan"), lambda t: median_filter(t, 3), lambda t: median_filter(t, 3), x64, "classical, 64 px")
    for t in tags:
        if t not in reg: print("tag absent:", t); continue
        G = reg[t].eval()
        p = _count_params(G)
        fl = _flops(G, x64[:1].to(next(G.parameters()).device))
        Gg = G.to(device); fgpu = lambda a, G=Gg: G(a)
        gcpu = __import__("copy").deepcopy(G).to(cpu).eval(); fcpu = lambda a, G=gcpu: G(a)
        row(names.get(t, t) + " @64", p, fl, fgpu, fcpu, x64, "network input 64 px")
        # pipeline complet a 224 px (reduction, reseau, agrandissement), comme dans le scenario '224'
        f224g = lambda a, G=Gg: denoise_at_native_res(G, a)
        f224c = lambda a, G=gcpu: denoise_at_native_res(G, a)
        row(names.get(t, t) + " @224 (round trip)", p, float("nan"), f224g, f224c, x224, "224 -> 64 -> net -> 224")
    path = os.path.join(OUT_DIR, "computational_cost.csv")
    with open(path, "w", newline="") as f:
        w = _csv.writer(f); w.writerow(["method", "params", "GFLOPs_1img", "ms_per_img_GPU", "ms_per_img_CPU", "GPU_power_W", "note"]); w.writerows(rows)
    print("->", path, "| GPU :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "aucun")
    return rows

# ------------------------------ CELL 13 : jeu externe (.bin) ------------------------------
def load_bin_pairs(path, size=224):
    """Format insightface (cfp_fp.bin, agedb_30.bin) : pickle (liste de JPEG, liste issame). Paires = images 2i, 2i+1."""
    with open(path, "rb") as f:
        bins, issame = pickle.load(f, encoding="bytes")
    n = len(issame)
    arr = np.zeros((2 * n, size, size, 3), np.uint8)
    for i in range(2 * n):
        b = bins[i]
        b = b.tobytes() if hasattr(b, "tobytes") else bytes(b)
        arr[i] = np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((size, size), Image.BILINEAR))
    X = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
    return X, np.array(issame, dtype=int)

def _eer(s, y):
    o = np.argsort(-s, kind="stable"); yy = y[o]
    fpr = np.cumsum(1 - yy) / (1 - y).sum(); fnr = 1 - np.cumsum(yy) / y.sum()
    i = int(np.argmin(np.abs(fpr - fnr))); return float((fpr[i] + fnr[i]) / 2)

_SKIP = ("vgg", "celeb", "lfw", "img_align", "train", "images", "checkpoint")

def _walk_limited(root, maxdepth=6):
    """os.walk avec profondeur limitee, en evitant les gros datasets d'images (VGGFace2, CelebA, LFW)."""
    root = root.rstrip("/"); d0 = root.count("/")
    for cur, dirs, files in os.walk(root):
        if cur.count("/") - d0 >= maxdepth:
            dirs[:] = []
        dirs[:] = [d for d in dirs if not any(k in d.lower() for k in _SKIP)]
        yield cur, files

def _find_bin(name, root="/kaggle/input"):
    for cur, files in _walk_limited(root):
        if f"{name}.bin" in files:
            return [os.path.join(cur, f"{name}.bin")]
    return []

def _list_bins(root="/kaggle/input"):
    n = 0
    for cur, files in _walk_limited(root):
        for f in files:
            if f.endswith(".bin"):
                print("   ", os.path.join(cur, f)); n += 1
    if n == 0:
        print("    (aucun .bin) ; contenu de premier niveau :", [os.path.join(root, d) for d in sorted(os.listdir(root))][:20])

def _download_bin(name, dest="/kaggle/working/ext_bins"):
    """Repli : telecharge <name>.bin depuis HuggingFace (gaunernst/face-recognition-eval, ~76 Mo). Necessite Internet=ON."""
    import urllib.request
    os.makedirs(dest, exist_ok=True); path = os.path.join(dest, f"{name}.bin")
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return [path]
    url = f"https://huggingface.co/datasets/gaunernst/face-recognition-eval/resolve/main/{name}.bin"
    try:
        print(f"[ext] telechargement {url}")
        urllib.request.urlretrieve(url, path)
        return [path] if os.path.getsize(path) > 1_000_000 else []
    except Exception as e:
        print(f"[ext] telechargement impossible ({type(e).__name__}: {e}) -> active Internet dans les parametres du notebook ou attache un dataset avec les .bin")
        return []

def _show_inputs(root="/kaggle/input", depth=3, maxn=25):
    """Affiche l'arborescence (limitee) de chaque dataset attache, pour diagnostiquer les chemins."""
    for d in sorted(os.listdir(root)):
        print("  *", os.path.join(root, d))
        for cur, files in _walk_limited(os.path.join(root, d), maxdepth=depth):
            sub = sorted(os.listdir(cur))[:maxn]
            print("      ", cur.replace(root, ""), "->", sub)

def run_external(dataset="cfp_fp", kinds=("vggface2", "casia"), bs=128, root="/kaggle/input"):
    found = _find_bin(dataset, root)
    if not found:
        found = _download_bin(dataset)   # repli : Internet active dans les parametres du notebook
    if not found:
        print(f"[ext] {dataset}.bin introuvable sous {root} -> le dataset attache ne contient pas ce fichier. Contenu .bin visible :")
        _list_bins(root); return
    X, y = load_bin_pairs(found[0]); n = len(y)
    i1, i2 = np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)
    print(f"[ext] {dataset}: {n} paires ({int(y.sum())} positives) depuis {found[0]}")
    reg = _denoiser_registry()
    class _Id(torch.nn.Module):
        def forward(self, x): return x
    C = {"clean": make_preprocess_fn(False), "noisy": make_preprocess_fn(True),
         "med3_224": make_median_fn(3, lowres=False),
         "lr_clean": make_lowres_fn(None, use_noise=False), "lr_noisy": make_lowres_fn(None, use_noise=True),
         "lr_median3": make_median_fn(3, lowres=True)}
    for t in ("dncnn", "dncnn_id", "nafnet", "restormer_id", "v3_id", "proposed"):
        if t in reg:
            C[f"{t}_denoised"] = make_preprocess_fn(True, reg[t], True)
            C[f"lr_{t}"] = make_lowres_fn(reg[t], use_noise=True)
    rows, sims = [], {}
    for kind in kinds:
        emb_fn, name, indep, _ = load_independent_recognizer(kind)
        if emb_fn is None: continue
        for cond, fn in C.items():
            E = embed_all(emb_fn, fn, X, 1.0, bs).float().numpy()
            s = (E[i1] * E[i2]).sum(1); sims[(kind, cond)] = s
            rows.append([dataset, kind, cond, round(fast_auc(s, y), 4), round(tar_at_far(s, y, 0.01), 4), round(_eer(s, y), 4),
                         round(float(lfw_10fold_acc(s, y).mean()) * 100, 2)])
            print(rows[-1])
    path = os.path.join(OUT_DIR, f"external_{dataset}.csv")
    with open(path, "w", newline="") as f:
        w = _csv.writer(f); w.writerow(["dataset", "recognizer", "condition", "AUC", "TAR@FAR1%", "EER", "acc10fold_%"]); w.writerows(rows)
    # contrastes apparies (DeLong ; PAS de groupes d'identite dans les .bin -> pas de bootstrap par identite)
    pr = []
    for kind in kinds:
        for a, b in [("med3_224", "dncnn_denoised"), ("med3_224", "dncnn_id_denoised"), ("med3_224", "noisy"),
                     ("lr_dncnn_id", "lr_median3"), ("lr_dncnn", "lr_median3"), ("lr_median3", "lr_noisy")]:
            if (kind, a) in sims and (kind, b) in sims:
                d, lo, hi, p = delong_paired(sims[(kind, a)], sims[(kind, b)], y)
                pr.append([dataset, kind, a, b, round(d, 4), round(lo, 4), round(hi, 4), p])
    with open(os.path.join(OUT_DIR, f"external_{dataset}_paired.csv"), "w", newline="") as f:
        w = _csv.writer(f); w.writerow(["dataset", "recognizer", "A", "B", "dAUC(A-B)", "ci_lo", "ci_hi", "p_delong"]); w.writerows(pr)
    print("->", path)
    return rows, pr

if __name__ == "__main__" or "CONFIG" in globals():
    pass  # appeler : run_cost() ; run_external('cfp_fp') ; run_external('agedb_30')
