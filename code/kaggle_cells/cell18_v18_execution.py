# %% CELL 18 — [v18] EXECUTION (mode "Save & Run All" : chaque bloc est isole ; reprise automatique sur checkpoints)
import traceback as _tb
print("[v18] datasets attaches :"); _show_inputs()

_blocks = [
    ("A  debruiteurs DnCNN/NAFNet entraines a 224 px", lambda: v18_train_all()),
    ("A+D comparaison principale sur LFW (3 reconnaisseurs)", lambda: run_v18_main()),
    ("C  grille classique reglee sur validation", lambda: run_v18_grid_validation()),
    ("B  decomposition du bruit et bruits hors distribution", lambda: run_v18_decomposition()),
    ("E  benchmarks externes (nouvelles conditions)", lambda: run_v18_external()),
]
for _name, _fn in _blocks:
    print(f"\n{'='*78}\n===== [v18] {_name} =====\n{'='*78}")
    t0_ = time.time()
    try:
        _fn()
    except Exception as _e:
        print(f"!! [v18] {_name} a echoue : {type(_e).__name__}: {_e}")
        _tb.print_exc()
    print(f"[v18] bloc termine en {(time.time()-t0_)/60:.1f} min")
print("\n[v18] termine -> v18_*.csv et v18_*.npz dans", OUT_DIR)
