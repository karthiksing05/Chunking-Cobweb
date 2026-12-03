# Figure 2 notes (draft)

Files: fig2.py (reads the sources below, prints every plotted number), fig2_wide.pdf/.png (7 x 2.2 in), fig2_2x2.pdf/.png (3.4 x 3.5 in).
Convention (revised): panels (a) TN07 and (b) GG99 are normalized, human and model each divided by their own largest absolute effect (different units: points / seconds vs span_w). Panels (c) RNA13 and (d) G02 are RAW, because human and model share units: (c) R is a unitless ratio plotted 0-1; (d) trained-minus-untrained endorsement in percentage points (registered median-split mapping), plotted 0-100. No dual axes.
Readout: span_w (primary) for the model in all panels.

## Draft caption
Figure 2: Model (orange squares) and human (blue circles) effects; model values use the span_w readout (stored-chunk score) in all panels. Panels (a) and (b) are normalized: human and model are each divided by their own largest absolute effect in the panel, because their units differ, so only the pattern across conditions is compared. Panels (c) and (d) are raw, because human and model share units. (a) Thompson and Newport (2007) Day-5 Phrase Test, experimental minus control accuracy, for the optional, repeated, moved, class-size, all-combined (Exp 3) and all-combined 5% (Exp 4) languages; human values (open circles) are read from the paper's figures (+-1.5 points). (b) Gomez and Gerken (1999) Exps 1-3, grammatical minus ungrammatical looking time (human, seconds) or span_w score (model). (c) Reeder, Newport and Aslin (2013) Exps 1-4, gap ratio R = (familiar - novel) / (familiar - ungrammatical), raw; human R computed from the published group means. (d) Gomez (2002) Exp 1 adults, trained minus untrained endorsement in percentage points by middle-element set size, raw; the model scores 100 points at every set size. Human values in (b)-(d) are printed in the papers; only (a) is figure-read.

## Plotted numbers (a, b normalized by own max; c, d plotted raw)
| Panel | Condition | Human raw | Model raw | Human plotted | Model plotted |
|---|---|---|---|---|---|
| a TN07 | Opt | 10.5 | +7.6 | .288 | .178 |
| a | Rep | 25.5 | +8.7 | .699 | .203 |
| a | Move | 21.5 | +15.3 | .589 | .357 |
| a | Size | -3.0 | +0.0 | -.082 | .000 |
| a | Comb (Exp 3) | 25.5 | +22.2 | .699 | .519 |
| a | Comb 5% (Exp 4) | 36.5 | +42.8 | 1.000 | 1.000 |
| b GG99 | Exp 1 | 6.71-4.61 = 2.10 s | +1.083 | .886 | .369 |
| b | Exp 2 | 8.00-5.99 = 2.01 s | +1.559 | .848 | .531 |
| b | Exp 3 | 8.82-6.45 = 2.37 s | +2.935 | 1.000 | 1.000 |
| c RNA13 | E1 | R .075 (3.78/3.69/2.58) | .34 | .075 | .34 |
| c | E2 | .087 (3.54/3.47/2.74) | .53 | .087 | .53 |
| c | E3 | .330 (3.79/3.48/2.85) | .81 | .330 | .81 |
| c | E4 | .277 (4.01/3.458/2.014) | .80 | .277 | .80 |
| d G02 | set 2 | 20 | 100 | 20 | 100 |
| d | set 6 | 33 | 100 | 33 | 100 |
| d | set 12 | 30 | 100 | 30 | 100 |
| d | set 24 | 80 | 100 | 80 | 100 |

## Sources
- Model: TN07 (span_w D5, "phrase" lines), GG99 (span_w full, G-U diff), RNA13 (span_w full R): experiments/v3/results/psych2_readout/summary.txt. G02: experiments/v3/results/psych_g02/summary.txt ("arm full, score span_w (PRIMARY)", Exp 1 adults, D).
- Human TN07: docs/TN07_PROTOCOL.md "Human results" bar-height tables, Phrase D5 rows (Exp 1-2 table; Exp 3 / Exp 4 columns). GG99: docs/GG99_PROTOCOL.md Result lines (Exps 1-3). RNA13: docs/RNA13_PROTOCOL.md section 1 table (means; R computed). G02: docs/G02_PROTOCOL.md Exp 1 Table 2.
- Cross-check: TABLE1_VERIFIED.md items 50-52, 60-62, 35 agree (TN07 class-size -3.0 at Day 5; RNA R .07/.09/.33/.28; GG99 times).

## Figure-read / caveats
- Figure-read: all TN07 human values (bar heights +-1.5 points; each effect is a difference of two reads, so about +-2). Everything else is text-printed.
- RNA13 human R: computed from means = .075/.087/.330/.277; protocol prints .08/.09/.33/.27 (rounding, +-.01).
- Opt Day-5 human effect 10.5 is from the bar table (89 / 78.5); TABLE1_VERIFIED quotes Day 1 values (11.5) for opt/repeated; this figure uses Day 5.
- G02 model Exp 1 D is a ceiling (trained 100%, untrained 0%) at every set size: span_w is deterministic here, so the set-size pattern is absent; G02 Exp 2 (infants) and follow-up not plotted.
- Post hoc readout: span_w replaced the registered logZ for TN07, GG99, RNA13 after logZ outcomes were known (PSYCH2_READOUT / psych2 summary header). G02 span_w was chosen before any result.
- Font: DejaVu Serif (Times unavailable on node); swap in the CogSci template font if needed.
