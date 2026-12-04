"""Render the assessment after running model.py and the organizer's score.py."""

from pathlib import Path

import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from model import CANDIDATES, select

ROOT = Path(__file__).resolve().parent


def read(name):
    return pd.read_csv(ROOT / "results" / (name + ".csv"))


scores = read("windows")
winner = select(scores)
wide = scores.pivot(index="model", columns="start", values="mae")
wide["mean"] = wide[[5, 7]].mean(axis=1)
diag = scores[(scores.start == 9) & (scores.model == winner)].iloc[0]
names = dict(
    tree="LightGBM per mile",
    direct="LightGBM total price",
    weighted="LightGBM distance-weighted",
    no_market="LightGBM without index",
    baseline="Median per mile",
    ridge="Robust ridge",
    anchored="Weekly ridge",
    blend="LightGBM + robust ridge",
    anchored_blend="LightGBM + weekly ridge",
    catboost="CatBoost per mile",
    with_quote="Include quote",
    weight_missing="Mask negative weights",
)
ink = "#132D43"
teal = "#006C68"
rust = "#A74129"
gray = "#496276"
pale = "#EFF4F6"
c = Canvas(str(ROOT / "Freight-rates.pdf"), pagesize=(1080, 608), invariant=1)
c.setTitle("Freight rate prediction | Mahmoud Mousatat")


def text(x, y, s, n=17, font="Helvetica", color=ink, right=False):
    c.setFillColor(HexColor(color))
    c.setFont(font, n)
    (c.drawRightString if right else c.drawString)(x, 608 - y, str(s))


def box(x, y, w, h, color=pale):
    c.setFillColor(HexColor(color))
    c.rect(x, 608 - y - h, w, h, fill=1, stroke=0)


def title(page, section, s):
    if page > 1:
        c.showPage()
    box(0, 0, 1080, 6, teal)
    text(
        44,
        38,
        "MAHMOUD MOUSATAT    /    FREIGHT RATE PREDICTION",
        13,
        "Helvetica-Bold",
        teal,
    )
    text(
        1036,
        38,
        f"{section.upper()}     /     0{page}",
        13,
        "Helvetica-Bold",
        gray,
        True,
    )
    text(44, 85, s, 30, "Helvetica-Bold")


def lines(x, y, *rows, n=17):
    for i, row in enumerate(rows):
        text(x, y + i * (n + 6), row, n)


def label(x, y, s):
    text(x, y, s, 18, "Helvetica-Bold", teal)


def foot(s):
    text(44, 579, s, 13, "Helvetica", gray)


def table(y, cols, rows, highlight=None, width=795, height=29):
    for i, row in enumerate(rows):
        top = y + i * height
        box(
            44,
            top,
            width,
            height - 1,
            ink
            if i == 0
            else "#D4EDE7"
            if i == highlight
            else pale
            if i % 2
            else "#FAFBFC",
        )
        for j, (x, val) in enumerate(zip(cols, row)):
            text(
                x,
                top + height * 0.70,
                val,
                15,
                "Helvetica-Bold" if i in (0, highlight) else "Helvetica",
                "#FFFFFF" if i == 0 else ink,
                j > 0,
            )


title(1, "Data audit", "A price signal changes direction from month to month")
lines(
    44,
    123,
    "Estimate the total posted price of 12,000 November and December loads using 48,000 earlier loads from 2025.",
)
label(44, 176, "Quote signal vs. dollars per mile")
text(44, 202, "Monthly Pearson correlation, January to October", 15, color=gray)
vals = read("patterns").iloc[1:11].quote_corr
box(44, 305, 490, 1, gray)
for i, v in enumerate(vals):
    x = 53 + i * 48
    h = abs(v) * 146
    box(x, 305 - h if v > 0 else 305, 28, h, teal if v > 0 else rust)
    text(x - 3, 297 - h if v > 0 else 322 + h, f"{v:+.2f}", 12)
    text(x, 421, "Jan Feb Mar Apr May Jun Jul Aug Sep Oct".split()[i], 13)
label(580, 176, "What to trust")
lines(
    580,
    207,
    "Distance and total price correlate strongly (0.91).",
    "Test both total price and price per mile as targets.",
    "Omit the quote signal and shipment ID.",
)
label(580, 301, "What to repair")
lines(
    580,
    331,
    "292 negative weights have a median magnitude",
    "of 31,822 lb, close to 31,494 lb for positive loads.",
    "Assume sign errors. Fill 300 missing weights with",
    "the training median magnitude. Where used, fill",
    "374 missing index values from recent history.",
)
label(44, 477, "Check the assumptions on the same LightGBM model")
lines(
    44,
    506,
    f"Mean selection error was ${wide.at['tree', 'mean']:.2f} per load. Adding the quote gave ${wide.at['with_quote', 'mean']:.2f}.",
    f"Treating negative weights as missing gave ${wide.at['weight_missing', 'mean']:.2f}. Neither check selects the winner.",
)
foot(
    "Data audit and controlled comparisons   /   results/audit.csv, patterns.csv and windows.csv"
)


title(2, "Model selection", "Compare dollar errors two months ahead")
lines(
    44,
    119,
    "Training starts in January and stops before each test. Rank by mean absolute error (MAE) per shipment.",
    "May-June and July-August count equally. The later September-October check does not affect the ranking.",
)
rows = [["Candidate", "May-Jun", "Jul-Aug", "Mean", "Sep-Oct"]]
for name, r in wide.loc[CANDIDATES].sort_values("mean").iterrows():
    rows.append([names[name], *[f"${r[k]:,.2f}" for k in (5, 7, "mean", 9)]])
table(173, [56, 410, 525, 650, 792], rows, 1, 765, 28)
label(845, 202, "Train / test loads")
for i, m in enumerate([5, 7, 9]):
    s = scores[scores.start == m].iloc[0]
    text(845, 242 + i * 62, ["May - Jun", "Jul - Aug", "Sep - Oct"][i], 15, color=gray)
    text(845, 265 + i * 62, f"{int(s.train_n):,} / {int(s.n):,}", 17, "Helvetica-Bold")
lines(
    44,
    513,
    "All ten months informed exploration. Earlier results were visible before expanding",
    "the comparison. Treat these as historical diagnostics. Only Spotter holds the final labels.",
    n=16,
)
foot(
    "Dollar MAE is the selection objective. Blends use equal weights. The final evaluation metric is unknown."
)

title(3, "Error analysis", "Where does the selected model miss?")
text(
    44,
    123,
    f"{names[winner]}   /   September and October   /   9,523 shipments",
    18,
    color=teal,
)
s = read("segments")
cut = s[(s.model == winner) & (s.start == 9) & (s.field == "miles")].set_index("group")
rows = [["Distance in miles", "Loads", "MAE", "Median |error|", "Mean error", "RMSE"]]
for tag, r in [
    ("Up to 500", cut.loc["short"]),
    ("Over 500 to 1,500", cut.loc["medium"]),
    ("Over 1,500", cut.loc["long"]),
    ("All distances", diag),
]:
    rows.append(
        [
            tag,
            f"{int(r.n):,}",
            *[f"{r[k]:,.2f}" for k in ("mae", "medae", "bias", "rmse")],
        ]
    )
table(148, [56, 335, 474, 666, 837, 1012], rows, 4, 990, 33)
text(
    44,
    339,
    "All errors are in dollars. Negative mean error indicates underpricing. RMSE gives large misses more weight.",
    15,
    color=gray,
)
stress = read("city_stress")
label(44, 387, "Large misses and shifting bias")
jul = scores[(scores.start == 7) & (scores.model == winner)].bias.iloc[0]
lines(
    44,
    415,
    f"The largest 95 misses account for {diag.tail_share:.1%} of squared error. Mean error changed",
    f"from {jul:+.2f} dollars in July-August to {diag.bias:+.2f} in September-October. No fixed offset was applied.",
)
label(44, 482, "New cities affect 1,447 of the 12,000 final loads")
lines(
    44,
    511,
    f"On the same {int(stress.n.iloc[0]):,} test loads, MAE was ${stress.mae.iloc[0]:.2f} with all training cities and",
    f"${stress.mae.iloc[1]:.2f} after withholding four. Removing cities also reduces the training sample.",
)
foot("Reproducible diagnostics   /   results/segments.csv and city_stress.csv")


title(4, "Implementation", "Weight each per-mile mistake by the trip distance")
lines(
    44,
    126,
    "A $0.10 error per mile costs $20 over 200 miles and $200 over 2,000. Weighting absolute loss by",
    "distance makes the training objective proportional to absolute dollar error. Trees learn interactions",
    "between route, equipment, weight, calendar and market. Training retains all extreme posted prices.",
)
label(44, 223, "Selected lines from model.py")
source = (ROOT / "model.py").read_text(encoding="utf-8").splitlines()
for j, key in enumerate(
    [
        'x["lane"] =',
        "y = (history",
        "history.distance / history.distance.mean()",
        "model.fit(train",
        "rate *= distance",
        "by_id =",
        "template = template.assign",
    ]
):
    num, line = next((i, t) for i, t in enumerate(source, 1) if key in t)
    box(44, 239 + 26 * j, 972, 26, pale)
    text(58, 258 + 26 * j, f"{num:3}    {line.strip()}", 15, "Courier")
label(44, 463, "A narrow advantage")
lines(
    44,
    492,
    "Weighting won by $1.63 per load on the selection average. The unweighted tree",
    "did better in June-July, August-September and September-October. These checks",
    "overlap. Keep the original ranking rule without assuming a lasting advantage.",
    n=16,
)
foot(
    "Refit on January-October. Predict total dollars, round to cents and match the template by load ID."
)

title(5, "Fixed shipment", "What changes when only the pickup date moves?")
p = ROOT / "scorer_results" / "candidate_december.png"
image = ImageReader(str(p))
w, h = image.getSize()
c.drawImage(image, 30, 608 - 110 - 760 * h / w, 760, 760 * h / w)
chart = pd.read_csv(ROOT / "december_chart_inputs.csv").predicted_rate
label(811, 160, "31 daily estimates")
text(811, 197, f"${chart.min():.2f} - ${chart.max():.2f}", 21, "Helvetica-Bold")
lines(
    811,
    242,
    "Historical coordinates",
    "and the median index",
    "from the last 4,500",
    "training rows stay fixed.",
    n=16,
)
lines(
    44,
    478,
    "Weekday, day of month and proximity to a federal holiday can move this curve.",
    "The index is assumed available for ordinary loads. The chart cannot capture daily",
    "market shocks or establish a December trend from January-October history.",
    n=16,
)
foot(
    "Official chart from score.py. Codex wrote the implementation, ran the experiments and drafted this report."
)
c.linkURL("https://github.com/Mousatat/freight-rate-forecast", (44, 565, 480, 590))
c.save()
