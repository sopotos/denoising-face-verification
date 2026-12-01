# %% CELL 20 — [v19] EXECUTION (mode "Save & Run All" : blocs isoles, reprise automatique sur checkpoints)
import traceback as _tb
print("[v19] datasets attaches :"); _show_inputs()
_blocks19 = [
    ("A  entrainement des graines s1 (existante), s2, s3 de DnCNN/NAFNet a 224 px", lambda: v19_train_seeds()),
    ("B  evaluation LFW : 3 reconnaisseurs x 3 graines de bruit x 3 graines d'entrainement", lambda: run_v19_eval()),
]
for _name, _fn in _blocks19:
    print(f"\n{'='*78}\n===== [v19] {_name} =====\n{'='*78}")
    t0_ = time.time()
    try:
        _fn()
    except Exception as _e:
        print(f"!! [v19] {_name} a echoue : {type(_e).__name__}: {_e}")
        _tb.print_exc()
    print(f"[v19] bloc termine en {(time.time()-t0_)/60:.1f} min")
print("\n[v19] termine -> v19_*.csv et v19_*.npz dans", OUT_DIR)
