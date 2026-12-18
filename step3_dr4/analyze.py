#!/usr/bin/env python3
"""Step 3 analysis: calibrate the detection threshold on the nulls, then map
recovery rate against P, SNR, eccentricity and magnitude.

Outputs (all under mine/):
  threshold.json      the FROZEN detection thresholds and how they were set
  fpr_table.txt       null distribution of the detection statistic
  recovery.txt        the recovery / FPR maps
  fig_recovery.png    the maps
"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = '/Users/antoine/gaia_hunt/mine'
PS = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0]
SNRS = [3.0, 5.0, 8.0, 12.0, 20.0]
ES = [0.0, 0.3, 0.6, 0.9]
TPL_IDS = [0, 5, 11]
PERIOD_TOL = 0.20      # recovered period must be within 20% of injected

z = np.load(f'{HERE}/campaign_results.npz', allow_pickle=True)
meta = [json.loads(m) for m in z['meta']]
dchi2, cellP = z['dchi2'], z['cellP']
tpl_info = json.load(open(f'{HERE}/campaign_templates.json'))['templates']
gof = {t: tpl_info[t]['gmag'] for t in range(len(tpl_info))}

is_null = np.array([m['kind'] == 'null' for m in meta])
tpl_of = np.array([m['tpl'] for m in meta])

out = []


def emit(s=''):
    print(s)
    out.append(s)


# ------------------------------------------------------------------ FPR
emit("=" * 92)
emit("A. NULL CALIBRATION  (1002 companion-free datasets: real DR4 epochs, real noise)")
emit("=" * 92)
emit("")
emit("   The detection statistic is  max dchi2  over the (P, e, M0) grid, i.e. it already")
emit("   includes the look-elsewhere effect of the whole period search.")
emit("")
hdr = f"{'template':<26}{'G':>6}{'N_pts':>7}{'med':>8}{'90%':>8}{'99%':>8}{'99.9%':>9}{'max':>9}"
emit(hdr)
emit("-" * 92)
null_all = dchi2[is_null]
for t in TPL_IDS:
    v = dchi2[is_null & (tpl_of == t)]
    emit(f"G={gof[t]:5.2f} n={len(v):<4}"
         f"{'':<12}{np.median(v):>8.1f}{np.percentile(v,90):>8.1f}"
         f"{np.percentile(v,99):>8.1f}{np.percentile(v,99.9):>9.1f}{v.max():>9.1f}")
emit("-" * 92)
emit(f"{'ALL NULLS':<26}{'':<6}{len(null_all):>7}"
     f"{np.median(null_all):>8.1f}{np.percentile(null_all,90):>8.1f}"
     f"{np.percentile(null_all,99):>8.1f}{np.percentile(null_all,99.9):>9.1f}"
     f"{null_all.max():>9.1f}")
emit("")
# per-template thresholds at two target false positive rates
emit("   Frozen thresholds (per star), by target false-positive rate:")
emit("")
emit(f"   {'template':<20}{'G':>6}{'N':>6}{'FPR=1%':>12}{'FPR=0.1%':>12}{'FPR=0.01%':>12}")
emit("   " + "-" * 66)
thr = {}
for t in TPL_IDS:
    v = dchi2[is_null & (tpl_of == t)]
    t1 = float(np.percentile(v, 99))
    t2 = float(np.percentile(v, 99.9))
    t3 = float(np.percentile(v, 99.99))
    thr[t] = dict(fpr1=t1, fpr01=t2, fpr001=t3, gmag=gof[t],
                  n_pts=tpl_info[t]['n_epochs'], sigma_med=tpl_info[t]['sigma_med'])
    emit(f"   G={gof[t]:5.2f}{'':<10}{gof[t]:>6.2f}{tpl_info[t]['n_epochs']:>6}"
         f"{t1:>12.1f}{t2:>12.1f}{t3:>12.1f}")
emit("")

# ------------------------------------------------------------------ recovery
THR = {t: thr[t]['fpr001'] for t in TPL_IDS}     # 0.01% FPR  (see text)
THR_MAIN = {t: thr[t]['fpr01'] for t in TPL_IDS}  # 0.1%  FPR
emit("=" * 92)
emit("B. RECOVERY / FALSE-POSITIVE MAPS")
emit("=" * 92)
emit("")
emit("   A cell counts as RECOVERED when dchi2 > threshold(template) AND the recovered")
emit(f"   period is within {PERIOD_TOL:.0%} of the injected one.")
emit("")

inj = ~is_null
for t in TPL_IDS:
    emit("-" * 92)
    emit(f"TEMPLATE G = {gof[t]:.2f}  (N_pts={tpl_info[t]['n_epochs']}, "
         f"sigma_med={tpl_info[t]['sigma_med']:.3f} mas, "
         f"threshold dchi2={THR_MAIN[t]:.1f} at FPR=0.1%)")
    emit("-" * 92)
    for e in ES:
        emit(f"  e = {e:.1f}    rows = injected SNR, cols = period [yr]")
        emit("        SNR " + "".join(f"{p:>8.1f}" for p in PS))
        for snr in SNRS:
            cells = []
            for P in PS:
                sel = inj & (tpl_of == t) & (np.array([m['P'] for m in meta]) == P) \
                    & (np.array([m['snr'] for m in meta]) == snr) \
                    & (np.array([m['ecc'] for m in meta]) == e)
                if sel.sum() == 0:
                    cells.append(np.nan); continue
                m = sel & (dchi2 > THR_MAIN[t]) & \
                    (np.abs(cellP - P) / P < PERIOD_TOL)
                cells.append(m.sum() / sel.sum())
            emit(f"     {snr:5.1f} " + "".join(
                ("     ---" if not np.isfinite(c) else f"{c*100:7.0f}%") for c in cells))
        emit("")

# ------------------------------------------------------------------ SNR50
emit("=" * 92)
emit("C. SNR AT 50% RECOVERY  (interpolated in log SNR, averaged over templates)")
emit("=" * 92)
emit("")
emit(f"   {'e':>5} " + "".join(f"{p:>9.1f}" for p in PS) + "     <- period [yr]")
snr_of = np.array([m['snr'] for m in meta])
P_of = np.array([m['P'] for m in meta])
e_of = np.array([m['ecc'] for m in meta])
for e in ES:
    row = []
    for P in PS:
        rec = []
        for snr in SNRS:
            sel = inj & (P_of == P) & (snr_of == snr) & (e_of == e) & \
                  np.isin(tpl_of, TPL_IDS)
            if sel.sum() == 0:
                rec.append(np.nan); continue
            m = np.zeros(sel.sum(), dtype=bool)
            k = 0
            for i in np.where(sel)[0]:
                m[k] = bool(dchi2[i] > THR_MAIN[tpl_of[i]]) and \
                       abs(cellP[i] - P) / P < PERIOD_TOL
                k += 1
            rec.append(m.mean())
        rec = np.array(rec)
        ok = rec >= 0.5
        if ok.any() and (~ok).any():
            i1 = np.where(ok)[0][0]
            i0 = i1 - 1
            f = (0.5 - rec[i0]) / (rec[i1] - rec[i0])
            v = np.exp(np.log(SNRS[i0]) + f * (np.log(SNRS[i1]) - np.log(SNRS[i0])))
            row.append(v)
        elif ok.all():
            row.append(SNRS[0])
        else:
            row.append(np.nan)
    emit(f"   {e:5.1f} " + "".join(
        ("      ---" if not np.isfinite(v) else f"{v:9.1f}") for v in row))
emit("")

# ------------------------------------------------------------------ figures
fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), sharey=True)
for ax, t in zip(axes, TPL_IDS):
    im = np.full((len(SNRS), len(PS)), np.nan)
    for i, snr in enumerate(SNRS):
        for j, P in enumerate(PS):
            sel = inj & (tpl_of == t) & (P_of == P) & (snr_of == snr)
            if sel.sum() == 0:
                continue
            mm = sel & (dchi2 > THR_MAIN[t]) & (np.abs(cellP - P) / P < PERIOD_TOL)
            im[i, j] = mm.sum() / sel.sum()
    pc = ax.pcolormesh(range(len(PS) + 1), range(len(SNRS) + 1), im,
                       cmap='viridis', vmin=0, vmax=1, shading='flat')
    ax.set_xticks(np.arange(len(PS)) + 0.5); ax.set_xticklabels(PS)
    ax.set_yticks(np.arange(len(SNRS)) + 0.5); ax.set_yticklabels(SNRS)
    ax.set_xlabel('orbital period [yr]')
    ax.set_title(f'G = {gof[t]:.1f}   (thr $\\Delta\\chi^2$={THR_MAIN[t]:.0f})')
    for i in range(len(SNRS)):
        for j in range(len(PS)):
            if np.isfinite(im[i, j]):
                ax.text(j + 0.5, i + 0.5, f"{im[i,j]*100:.0f}", ha='center',
                        va='center', fontsize=7,
                        color='w' if im[i, j] < 0.6 else 'k')
axes[0].set_ylabel('injected SNR')
fig.suptitle('Recovery rate (all eccentricities pooled) - real Gaia DR4 epochs, '
             'epochalypse injection', fontsize=11)
fig.colorbar(pc, ax=axes, label='recovery fraction', fraction=0.02)
fig.savefig(f'{HERE}/fig_recovery.png', dpi=140, bbox_inches='tight')

json.dump(dict(
    statistic="max dchi2 over (P, e, M0) grid: 5-param null vs 9-param Keplerian",
    grid=dict(periods=150, eccs=5, m0s=6),
    period_tolerance=PERIOD_TOL,
    n_null=int(is_null.sum()), n_inj=int(inj.sum()),
    thresholds=thr,
    chosen=dict(level='FPR=0.1% per star', values=THR_MAIN),
    frozen_at='Step 3, before any candidate data was examined',
), open(f'{HERE}/threshold.json', 'w'), indent=1)

open(f'{HERE}/recovery.txt', 'w').write("\n".join(out))
print(f"\nwritten: recovery.txt, threshold.json, fig_recovery.png")
