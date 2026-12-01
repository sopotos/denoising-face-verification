import os
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..')
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

D = json.load(open(os.path.join(ROOT,'results','summary_all_results.json')))
OUT = os.path.join(ROOT,'figures')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'],
    'font.size': 9, 'axes.titlesize': 9.5, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.7,
    'figure.dpi': 100, 'savefig.dpi': 300,
})
# Okabe-Ito
C = dict(clean='#000000', noisy='#7F7F7F', med='#D55E00', rt='#56B4E9', nat='#0072B2', gan='#009E73', grid='#E6E6E6')
REC = [('vggface2', 'FaceNet (VGGFace2)'), ('casia', 'FaceNet (CASIA-WebFace)'), ('arcface_r100', 'ArcFace IResNet-100')]


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.png', bbox_inches='tight', facecolor='white')
    plt.close(fig)


# ------------------------------------------------------------------ Fig 1: protocol
def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 103); ax.set_ylim(0, 56); ax.axis('off')

    def box(x, y, w, h, t, fc='#F2F2F2', ec='#555555', bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.2', fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=7.6, fontweight='bold' if bold else 'normal', linespacing=1.15)

    def arr(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=8, lw=0.8, color='#333333'))

    rows = [
        (44, 'Round trip', [('Noise\n(224 px)', '#F2F2F2'), ('Down to 64 px\n(no antialiasing)', '#DCEBF7'), ('Denoiser\ntrained at 64 px', '#DCEBF7'), ('Up to\n224 px', '#DCEBF7')]),
        (26, 'Native 224', [('Noise\n(224 px)', '#F2F2F2'), ('Denoiser trained\nat 224 px', '#CFE3F3'), None, None]),
        (8, 'Low resolution', [('Down to 64 px\n(antialiased)', '#DCEBF7'), ('Noise\n(64 px)', '#F2F2F2'), ('Denoiser\ntrained at 64 px', '#DCEBF7'), ('Up to\n224 px', '#DCEBF7')]),
    ]
    xs = [20, 38, 56, 74]
    w, h = 14.5, 8.5
    for y, name, boxes in rows:
        ax.text(0.5, y + h / 2, name, ha='left', va='center', fontsize=8.2, fontweight='bold')
        px = None
        last = None
        for x, b in zip(xs, boxes):
            if b is None:
                continue
            box(x, y, w, h, b[0], fc=b[1]);
            if px is not None:
                arr(px + w + 0.4, y + h / 2, x - 0.4, y + h / 2)
            px = x; last = x
        box(92 - 0.5, y, 8.3, h, 'Frozen\nrecog.', fc='#FDEBD0')
        arr(last + w + 0.4, y + h / 2, 91.6, y + h / 2)
    ax.text(50, 54.5, 'Clean LFW image (224 × 224)  →  each row builds a degraded input; a 3 × 3 median filter replaces the denoiser as the classical control',
            ha='center', va='center', fontsize=7.8, style='italic')
    ax.text(50, 2.2, 'Cosine similarity of the two embeddings of a pair → AUC, TAR@FAR 1 %, EER; paired DeLong test, identity-cluster bootstrap, Holm correction',
            ha='center', va='center', fontsize=7.4)
    save(fig, 'F1_protocol')


# ------------------------------------------------------------------ Fig 2: AUC by scenario
def dot(ax, y, m, color, marker='o', filled=True):
    ax.errorbar(m['auc'], y, xerr=[[m['auc'] - m['lo']], [m['hi'] - m['auc']]], fmt=marker, ms=5.5, color=color,
                mfc=color if filled else 'white', mec=color, ecolor=color, elinewidth=1.0, capsize=2.2, zorder=3)


def fig2():
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.9))
    top = [('noisy', 'No denoising', C['noisy']), ('med3_224', 'Median 3×3', C['med']),
           ('rt_dncnn', 'DnCNN, round trip', C['rt']), ('rt_nafnet', 'NAFNet, round trip', C['rt']),
           ('n224_dncnn', 'DnCNN, native 224', C['nat']), ('n224_nafnet', 'NAFNet, native 224', C['nat'])]
    bot = [('lr_noisy', 'No denoising', C['noisy']), ('lr_median3', 'Median 3×3', C['med']),
           ('lr_dncnn', 'DnCNN', C['nat']), ('lr_nafnet', 'NAFNet', C['nat']), ('lr_proposed', 'GAN', C['gan'])]
    for j, (k, name) in enumerate(REC):
        M = D['main'][k]
        for r, (lst, title) in enumerate([(top, '224 px'), (bot, '64 px')]):
            ax = axes[r, j]
            for i, (cond, lab, col) in enumerate(lst):
                dot(ax, len(lst) - 1 - i, M[cond], col, filled=True)
            ax.set_yticks(range(len(lst)))
            ax.set_yticklabels([l for _, l, _ in lst][::-1] if j == 0 else [], fontsize=8)
            if r == 0:
                ax.axvline(M['clean']['auc'], color=C['clean'], ls='--', lw=0.9, zorder=1)
                ax.text(M['clean']['auc'], len(lst) - 0.35, 'clean ', ha='right', va='bottom', fontsize=7.5)
                ax.set_title(name, fontsize=9.3, pad=12)
            ax.grid(axis='x', color=C['grid'], lw=0.6, zorder=0)
            ax.set_ylim(-0.6, len(lst) - 0.1 + (0.35 if r == 0 else 0))
            if r == 1:
                ax.set_xlabel('AUC (LFW, 6,000 pairs)')
            if j == 0:
                ax.text(-0.62, 0.5, title, transform=ax.transAxes, rotation=90, ha='center', va='center', fontsize=9, fontweight='bold')
    fig.tight_layout(w_pad=0.8, h_pad=1.2)
    save(fig, 'F2_auc_scenarios')


# ------------------------------------------------------------------ Fig 3: round-trip penalty
def fig3():
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    pairs = [('n224_dncnn', 'rt_dncnn', 'DnCNN'), ('n224_nafnet', 'rt_nafnet', 'NAFNet')]
    x0 = np.arange(3); wd = 0.34
    for q, (a, b, lab) in enumerate(pairs):
        vals, lo, hi = [], [], []
        for k, _ in REC:
            r = [c for c in D['contrasts'][k] if c['A'] == a and c['B'] == b][0]
            vals.append(r['d']); lo.append(r['d'] - r['clo']); hi.append(r['chi'] - r['d'])
        ax.bar(x0 + (q - 0.5) * wd, vals, wd * 0.92, yerr=[lo, hi], color=[C['nat'], '#7FB3D5'][q], capsize=2.5,
               error_kw=dict(lw=0.9, ecolor='#333333'), label=lab, zorder=3)
        for xi, v in zip(x0 + (q - 0.5) * wd, vals):
            ax.text(xi, v + 0.0035 + (0.006 if v > 0.04 else 0), f'+{v:.3f}', ha='center', va='bottom', fontsize=7.3)
    ax.set_xticks(x0); ax.set_xticklabels([n for _, n in REC])
    ax.set_ylabel('AUC gain of native 224 px\nover the round trip')
    ax.grid(axis='y', color=C['grid'], lw=0.6, zorder=0); ax.set_ylim(0, 0.095)
    ax.legend(frameon=False, loc='upper left', fontsize=8)
    save(fig, 'F3_round_trip_penalty')


# ------------------------------------------------------------------ Fig 4: noise decomposition
def fig4():
    noises = ['mixed', 'gauss', 'sp', 'stripe', 'speckle', 'poisson', 'jpeg', 'gauss25']
    labels = {'mixed': 'Mixed (training)', 'gauss': 'Gaussian only', 'sp': 'Salt-and-pepper only', 'stripe': 'Stripe only',
              'speckle': 'Speckle (unseen)', 'poisson': 'Poisson (unseen)', 'jpeg': 'JPEG q = 10 (unseen)', 'gauss25': 'Gaussian σ = 0.25 (unseen)'}
    recs = [('vggface2', 'FaceNet (VGGFace2)'), ('arcface_r100', 'ArcFace IResNet-100')]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 3.5), gridspec_kw=dict(width_ratios=[1, 1.15]))
    # (a) damage
    yy = np.arange(len(noises))[::-1]
    for q, (k, nm) in enumerate(recs):
        cl = D['main'][k]['clean']['auc']
        dm = []
        for n in noises:
            nz = D['main'][k]['noisy']['auc'] if n == 'mixed' else D['noise'][k]['noisy'][n]
            dm.append(cl - nz)
        a1.barh(yy + (0.2 if q == 0 else -0.2), dm, 0.38, color=['#E69F00', '#56B4E9'][q] if False else ['#0072B2', '#D55E00'][q], label=nm, zorder=3)
    a1.set_yticks(yy); a1.set_yticklabels([labels[n] for n in noises], fontsize=8)
    a1.set_xlabel('AUC lost to noise at 224 px\n(clean − noisy)'); a1.grid(axis='x', color=C['grid'], lw=0.6, zorder=0)
    a1.legend(frameon=False, fontsize=7.6, loc='upper center', bbox_to_anchor=(0.5,-0.28), ncol=2)
    a1.set_title('(a) Damage by noise model', fontsize=9.3)
    # (b) heatmap net - median
    cols = [('vggface2', 'n224_dncnn', 'VGGFace2\nDnCNN'), ('vggface2', 'n224_nafnet', 'VGGFace2\nNAFNet'),
            ('arcface_r100', 'n224_dncnn', 'ArcFace\nDnCNN'), ('arcface_r100', 'n224_nafnet', 'ArcFace\nNAFNet')]
    Z = np.zeros((len(noises), 4)); S = np.zeros((len(noises), 4), bool)
    for j, (k, net, _) in enumerate(cols):
        for i, n in enumerate(noises):
            if n == 'mixed':
                r = [c for c in D['contrasts'][k] if c['A'] == 'med3_224' and c['B'] == net][0]
                Z[i, j] = -r['d']; S[i, j] = r['robust']
            else:
                r = [c for c in D['noise_contrasts'][k] if c['noise'] == n and c['A'] == 'med3_224' and c['B'] == net][0]
                Z[i, j] = -r['d']; S[i, j] = r['sig']
    vmax = 0.02
    im = a2.imshow(Z, cmap='RdBu', vmin=-vmax, vmax=vmax, aspect='auto')
    for i in range(len(noises)):
        for j in range(4):
            a2.text(j, i, f'{Z[i, j]:+.4f}' + ('' if S[i, j] else '\n(n.s.)'), ha='center', va='center', fontsize=7.2,
                    color='white' if abs(Z[i, j]) > 0.012 else 'black', fontweight='bold' if S[i, j] else 'normal')
    a2.set_xticks(range(4)); a2.set_xticklabels([c[2] for c in cols], fontsize=7.8)
    a2.set_yticks(range(len(noises))); a2.set_yticklabels([])
    a2.set_title('(b) AUC of native-224 denoiser minus median 3×3', fontsize=9.3)
    a2.tick_params(length=0)
    for s in a2.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=a2, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=7)
    cb.set_label('blue: denoiser better; red: median better', fontsize=7.4)
    fig.tight_layout(w_pad=1.0)
    save(fig, 'F4_noise_decomposition')


# ------------------------------------------------------------------ Fig 5: seeds
def fig5():
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
    models = ['dncnn_s1', 'dncnn_s2', 'dncnn_s3', 'nafnet_s1', 'nafnet_s2', 'nafnet_s3']
    lab = ['DnCNN, seed 1', 'DnCNN, seed 2', 'DnCNN, seed 3', 'NAFNet, seed 1', 'NAFNet, seed 2', 'NAFNet, seed 3']
    for j, (k, name) in enumerate(REC):
        ax = axes[j]; df = D['v19'][k]['diff']
        for i, m in enumerate(models):
            r = df[m]; y = len(models) - 1 - i
            mean, mn, mx = -r['mean'], -r['mx'], -r['mn']    # net - median ; positive = network better
            col = C['nat'] if m.startswith('dncnn') else '#7FB3D5'
            ax.plot([mn, mx], [y, y], color=col, lw=2.2, solid_capstyle='round', zorder=2)
            ax.plot(mean, y, 'o', color=col, ms=5.5, mec='black', mew=0.5, zorder=3)
            ax.text(mx + 0.0003 * (k != 'casia') + 0.0006 * (k == 'casia'), y, f"{r['net_better']}/3", va='center', fontsize=7, color='#444444')
        ax.axvline(0, color='black', lw=0.8)
        ax.set_yticks(range(len(models)))
        if j == 0: ax.set_yticklabels(lab[::-1], fontsize=8)
        else: ax.tick_params(labelleft=False)
        ax.set_title(name, fontsize=9.1); ax.grid(axis='x', color=C['grid'], lw=0.6, zorder=0)
        ax.set_xlabel('AUC(network) − AUC(median)')
        lo_, hi_ = ax.get_xlim(); ax.set_xlim(min(lo_, -0.0003), hi_ + (0.0012 if k != 'casia' else 0.0025))
    fig.tight_layout(w_pad=0.6)
    save(fig, 'F5_training_seeds')


# ------------------------------------------------------------------ Fig 6: external
def fig6():
    sets = [('cfp_fp', 'CFP-FP'), ('agedb_30', 'AgeDB-30'), ('cplfw', 'CPLFW'), ('talfw', 'TALFW (adversarial)')]
    rec2 = [('vggface2', 'FaceNet (VGGFace2)'), ('arcface_r100', 'ArcFace IResNet-100')]
    conds = [('noisy', 'No denoising', C['noisy']), ('med3_224', 'Median 3×3', C['med']), ('rt_dncnn', 'DnCNN, round trip', C['rt']),
             ('n224_dncnn', 'DnCNN, native 224', C['nat']), ('n224_nafnet', 'NAFNet, native 224', '#4B9CD3')]
    fig, axes = plt.subplots(2, 4, figsize=(7.6, 4.3))
    for r, (k, rn) in enumerate(rec2):
        for c, (ds, dn) in enumerate(sets):
            ax = axes[r, c]; M = D['ext'][ds][k]
            for i, (cond, lab, col) in enumerate(conds):
                dot(ax, len(conds) - 1 - i, M[cond], col)
            ax.axvline(M['clean']['auc'], color='black', ls='--', lw=0.9, zorder=1)
            ax.set_yticks(range(len(conds)))
            ax.set_yticklabels([l for _, l, _ in conds][::-1] if c == 0 else [], fontsize=7.6)
            ax.grid(axis='x', color=C['grid'], lw=0.6, zorder=0)
            ax.tick_params(axis='x', labelsize=7)
            if r == 0:
                ax.set_title(dn, fontsize=8.6)
            if c == 0:
                ax.text(-1.25, 0.5, rn.replace(' IResNet-100', ''), transform=ax.transAxes, rotation=90, ha='center', va='center', fontsize=8.6, fontweight='bold')
            if r == 1:
                ax.set_xlabel('AUC', fontsize=8)
            ax.set_ylim(-0.6, len(conds) - 0.4)
            allv=[M[cc]['lo'] for cc,_,_ in conds]+[M[cc]['hi'] for cc,_,_ in conds]+[M['clean']['auc']]
            pad=(max(allv)-min(allv))*(0.12 if ds=='talfw' else 0.08); ax.set_xlim(min(allv)-pad, max(allv)+pad)
    fig.tight_layout(w_pad=0.5, h_pad=0.8)
    save(fig, 'F6_external')


for f in (fig1, fig2, fig3, fig4, fig5, fig6):
    f()
print(sorted(os.listdir(OUT)))
