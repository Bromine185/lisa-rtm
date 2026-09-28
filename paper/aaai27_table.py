"""Table 1 of the AAAI-27 student abstract, written from the scorer's own output. No number is typed here.

    venv/bin/python paper/aaai27_table.py [--with-empty] > paper/aaai27_table1.tex

Default: no "empty high band" row (the caption states its 22.0 dB SNR instead). With the row, the 28 Sep draft
needs about three more lines cut to fit two pages; without it, cutting the abstract's third paragraph fits exactly
(measured on a rebuild of the draft with the AAAI-27 kit, 9 pt references and the author block).

Reads (SOTA_WORK defaults to the main checkout's cache):
    <SOTA_WORK>/wide/score_wide.json   240 utterances, one draw: SNR, LSD, ViSQOL, c, deficit, loud, quiet
    <SOTA_WORK>/wide/truth/*.npy       the truth's high-band share per utterance, for the slope
    <SOTA_WORK>/core/score_core.json   32 utterances, 8 draws: corr, spread, above, CRPS

Conventions, the same ones the 28 Sep draft's two tables and its text use:
    our arms       the raw output, no baseband passthrough (as in results.json)
    FLowHigh       as shipped in the one-draw block; its trained prior restored (flowhigh_std1) in the 8-draw block
    CRPS           the fair estimator for samplers; a one-output model scores its MAE (crps_fair == crps at M = 1)
    slope          least-squares dB of per-utterance deficit per dB of the truth's HB share, on `wide` (240) for
                   every row. The draft's Table 2 used a 270-utterance pool (wide + ourtest) for some rows; its text
                   already quotes the 240 figure ("between -0.20 and -0.35 (240 utterances)").
    loud / quiet   deficit on the truth's top / bottom 25 % of frames by level (sota/score.py)
    c              coherent fraction Re<Y,W>/<Y,Y> per high-band third octave, then the mean
    spread         pooled HB ensemble variance x (1 + 1/M) over the squared error of the ensemble mean (1 = calibrated)
    above          % of HB bins where the truth lies above all M draws (ideal 100/(M+1) = 11 at M = 8)
The AAAI-27 kit's rules it follows: 9 pt (\\small), \\setlength{\\tabcolsep} only, caption under the table, and a
table* spanning both columns because 9 pt does not fit one column.
Bold marks the best model per column where best is defined (min: LSD, corr, CRPS; max: ViSQOL; nearest 0: deficit,
loud, quiet, slope; nearest 1: spread; nearest 11: above). SNR and c are not bolded: the paper's argument is that SNR
rewards an empty band, and c is ~0 for every row.
"""
import json, os, pathlib, sys
import numpy as np

WORK = pathlib.Path(os.environ.get("SOTA_WORK", "/Users/raghavsharma/projects/lisa-rtm/lisa_rtm_cache/sota/work"))
W = json.loads((WORK / "wide/score_wide.json").read_text())
C = json.loads((WORK / "core/score_core.json").read_text())


def hb_share(utt):  # identical to demo/tools/make_results_sota.py::hb_share (sota branch)
    y = np.load(WORK / "wide/truth" / f"{utt}.npy"); Y = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(y), 1 / 48000)
    return 10 * np.log10(Y[f >= 6000].sum() / Y.sum())


SHARE = {r["utt"]: hb_share(r["utt"]) for r in W["per_utt"]["ceiling"]}


def slope(cond):
    x = np.array([SHARE[r["utt"]] for r in W["per_utt"][cond]]); y = np.array([r["deficit"] for r in W["per_utt"][cond]])
    return float(np.polyfit(x, y, 1)[0])


# label, change, one-draw condition (wide), 8-draw condition (core), stochastic
RELEASED = [
    (r"FLowHigh (49\,M)", r"flow, one Euler step", "flowhigh", "flowhigh_std1", True),
    (r"AP-BWE (30\,M)", r"GAN, amp.\ + phase", "apbwe", "apbwe", False),
    (r"NU-Wave~2 (1.7\,M)", r"diffusion, 8 steps", "nuwave2", "nuwave2", True),
    (r"AudioSR (672\,M)", r"latent diffusion", "audiosr", "audiosr", True),
]
OURS = [
    (r"det\_paper (88\,k)", r"LISA's recipe, $L_1$", "ours_det_paper", "ours_det_paper", False),
    (r"det", r"+ spectral, $\lambda{=}0.01$", "ours_det", "ours_det", False),
    (r"es\_marg", r"point $\to$ draw [det]", "ours_es_marg", "ours_es_marg", True),
    (r"es\_dec", r"+ dec.\ noise [es\_marg]", "ours_es_dec_l0.01", "ours_es_dec_l0.01", True),
    (r"es\_erb", r"+ ERB term [es\_marg]", "ours_es_erb_l0.01", "ours_es_erb_l0.01", True),
    (r"es\_erb, $\lambda{=}0.1$", r"$\lambda\times10$ [es\_erb]", "ours_es_erb_l0.1", "ours_es_erb_l0.1", True),
    (r"es\_erb, $\lambda{=}0.001$", r"$\lambda/10$ [es\_erb]", "ours_es_erb_l0.001", "ours_es_erb_l0.001", True),
    (r"es\_dec\_erb, $\lambda{=}0.1$", r"dec.\ noise + ERB", "ours_es_dec_erb_l0.1", "ours_es_dec_erb_l0.1", True),
]
COLS = [  # key, header, format, best rule
    ("snr", "SNR", ".1f", None), ("lsd", "LSD", ".3f", "min"), ("visqol", "ViSQOL", ".2f", "max"),
    ("coh", "$c$", ".3f", None), ("deficit", "deficit", ".2f", "zero"), ("loud", "loud", ".1f", "zero"),
    ("quiet", "quiet", ".1f", "zero"), ("slope", "slope", ".2f", "zero"),
    ("corr", "corr.", ".3f", "min"), ("spread", "spread", ".3f", "one"), ("above", "above", ".0f", "ninth"),
    ("crps", "CRPS", ".3f", "min"),
]
CAPTION = (r"One scorer, eight unseen test speakers; each of our arms names, in brackets, the arm it changes. "
           r"ViSQOL in audio mode; %s. $c$: coherent fraction above 6\,kHz. Deficit on all frames, then on the "
           r"truth's loudest and quietest quarter (0 is right). Slope: dB of deficit per dB of the utterance's "
           r"high-band share (0 tracks it). Corr.: band-to-band correlation error. Spread: over a calibrated "
           r"ensemble's (1 is right). Above: \%% of high-band bins with the truth above every draw (11 is right). "
           r"A point model's CRPS is its MAE. FLowHigh's right block has its prior restored. Bold: best model.")


def row(label, change, wc, cc, stoch):
    w, c = W["agg"][wc], C["agg"][cc]
    return dict(label=label, change=change, snr=w["snr"], lsd=w["lsd"], visqol=w["visqol_audio"], coh=w["coh"],
                deficit=w["deficit"], loud=w["loud"], quiet=w["quiet"], slope=slope(wc), corr=c["corr_err_d0"],
                spread=c["spread_pooled_hb"] if stoch else None, above=100 * c["pit_hi"] if stoch else None,
                crps=c["crps_fair"] if c.get("crps_fair") is not None else c["crps"])


def fmt(v, f):
    if v is None:
        return "--"
    s = format(v, f)
    s = s[1:] if s.lstrip("-").strip("0.") == "" and s.startswith("-") else s      # no "-0.000"
    return ("$-$" + s[1:]) if s.startswith("-") else s


def main():
    empty = "--with-empty" in sys.argv
    rows = [row(*r) for r in RELEASED] + [row(*r) for r in OURS]
    best = {}
    for key, _, f, rule in COLS:
        if not rule:
            continue
        sc = [None if r[key] is None else float(format(r[key], f)) for r in rows]      # judge the printed value
        sc = [None if v is None else {"min": v, "max": -v, "zero": abs(v), "one": abs(v - 1), "ninth": abs(v - 100 / 9)}[rule] for v in sc]
        m = min(v for v in sc if v is not None)
        best[key] = {i for i, v in enumerate(sc) if v is not None and abs(v - m) < 1e-12}

    def line(i, r):
        cells = [r["label"], r["change"]]
        for key, _, f, rule in COLS:
            s = fmt(r[key], f)
            cells.append(r"\textbf{%s}" % s if rule and i in best[key] and s != "--" else s)
        return " & ".join(cells) + r" \\"

    n = len(COLS)
    out = [r"% Generated by paper/aaai27_table.py from the scorer's JSON; do not edit numbers by hand.",
           r"% Place just before \section{What Strains the First}: defined on page 1, it floats to the top of page 2.",
           r"% Not right after the abstract: a float defined in page 1's left column makes aaai2027.sty drop the",
           r"% copyright notice's height from that column, which then runs 20pt into the bottom margin.",
           r"\begin{table*}[t]", r"\centering\small\setlength{\tabcolsep}{1mm}",
           r"\begin{tabular}{@{}ll" + "r" * n + "@{}}", r"\toprule",
           r" & & \multicolumn{8}{c}{one draw, 240 utterances} & \multicolumn{4}{c}{8 draws, 32 utterances} \\",
           r"\cmidrule(lr){3-10}\cmidrule(lr){11-14}",
           r"model & change & " + " & ".join(h for _, h, _, _ in COLS) + r" \\", r"\midrule"]
    if empty:
        e = W["agg"]["ceiling"]
        out += [" & ".join([r"empty high band", r"nothing above 6\,kHz", fmt(e["snr"], ".1f"), fmt(e["lsd"], ".3f"),
                            fmt(e["visqol_audio"], ".2f")] + ["--"] * (n - 3)) + r" \\", r"\midrule"]
    out += [line(i, r) for i, r in enumerate(rows[:4])] + [r"\midrule"] + [line(4 + j, r) for j, r in enumerate(rows[4:])]
    out += [r"\bottomrule", r"\end{tabular}",
            r"\caption{%s}" % (CAPTION % ("the empty band tops SNR" if empty else r"an empty band scores 22.0\,dB SNR")),
            r"\label{tab:budget}\label{tab:sota}", r"\end{table*}"]
    print("\n".join(out))


if __name__ == "__main__":
    main()
