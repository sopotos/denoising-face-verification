# %% CELL 16 — [v18] cout de calcul + 8 jeux externes de la v17 : DEJA CALCULES (voir external_*.csv et computational_cost.csv de la v17)
# Mettre RUN_V17_EXTRAS = True pour les regenerer (environ 2 h de GPU).
RUN_V17_EXTRAS = False
import traceback as _tb
print("[v18] datasets attaches :"); _show_inputs()
if RUN_V17_EXTRAS:
    _blocks17 = [("cout de calcul", lambda: run_cost())]
    for _ds in ("lfw", "cfp_fp", "agedb_30", "cplfw", "calfw", "cfp_ff", "sllfw", "talfw"):
        _blocks17.append((_ds, (lambda d=_ds: run_external(d))))
    for _name, _fn in _blocks17:
        print(f"\n===== [v17] {_name} =====")
        try:
            _fn()
        except Exception as _e:
            print(f"!! [v17] {_name} a echoue : {type(_e).__name__}: {_e}")
            _tb.print_exc()
else:
    print("[v18] RUN_V17_EXTRAS = False -> cout de calcul et jeux externes v17 non relances.")
