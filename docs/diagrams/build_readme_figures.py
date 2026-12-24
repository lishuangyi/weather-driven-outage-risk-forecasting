#!/usr/bin/env python3
"""The three README figures as SVG, each in a light and a dark version: storm forecast, data flow, scores.

    python docs/diagrams/build_readme_figures.py           # flow and scores (scores from artifacts/runs/benchmark.json)
    python docs/diagrams/build_readme_figures.py --storm   # also the storm figure; needs `make models data predict`

Text uses the system fonts of the reader, because GitHub does not load web fonts inside an SVG image.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'docs' / 'assets'
SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
WIDTH = 840                                     # close to the README column, so font sizes are real pixels
RISK_BAND = (0.00100, 0.00160)                  # thresholds of ARC01 and ARC04

THEMES = {
    'light': {'bg': '#ffffff', 'ink': '#0f172a', 'muted': '#475569', 'grid': '#e2e8f0', 'line': '#64748b', 'border': '#cbd5e1',
              'model': '#c2410c', 'band': '#fde68a', 'band_opacity': 0.55, 'band_text': '#854d0e',
              'blue': '#2563eb', 'blue_fill': '#eff6ff', 'violet': '#7c3aed', 'violet_fill': '#f5f3ff',
              'orange': '#ea580c', 'orange_fill': '#fff1e6', 'green': '#059669', 'green_fill': '#ecfdf5'},
    'dark': {'bg': '#0d1117', 'ink': '#e6edf3', 'muted': '#9da7b3', 'grid': '#21262d', 'line': '#9da7b3', 'border': '#30363d',
             'model': '#fb923c', 'band': '#facc15', 'band_opacity': 0.17, 'band_text': '#fde047',
             'blue': '#60a5fa', 'blue_fill': '#0f1c2e', 'violet': '#a78bfa', 'violet_fill': '#1a1430',
             'orange': '#fb923c', 'orange_fill': '#2a1a0e', 'green': '#34d399', 'green_fill': '#0c2119'},
}


class Svg:
    def __init__(self, slug: str, theme: str, height: int, title: str, desc: str):
        self.path = ASSETS / f'readme-{slug}-{theme}.svg'
        self.c = THEMES[theme]
        self.out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" '
                    f'role="img" aria-labelledby="{slug}-title {slug}-desc" font-family="{SANS}">',
                    f'<title id="{slug}-title">{title}</title>', f'<desc id="{slug}-desc">{desc}</desc>',
                    f'<rect width="100%" height="100%" fill="{self.c["bg"]}"/>']

    def text(self, x, y, s, color='ink', size=12.5, weight=400, anchor='start', halo=False):
        extra = f' paint-order="stroke" stroke="{self.c["bg"]}" stroke-width="5" stroke-linejoin="round"' if halo else ''
        self.out.append(f'<text x="{x:.1f}" y="{y:.1f}" fill="{self.c[color]}" font-size="{size}" font-weight="{weight}" '
                        f'text-anchor="{anchor}"{extra}>{s}</text>')

    def line(self, x1, y1, x2, y2, color, width=1.0, extra=''):
        self.out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{self.c[color]}" '
                        f'stroke-width="{width}"{extra}/>')

    def box(self, x, y, w, h, fill, stroke, width=1.3, radius=8):
        self.out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{self.c.get(fill, fill)}" '
                        f'stroke="{self.c[stroke]}" stroke-width="{width}"/>')

    def dot(self, x, y, r, fill, stroke, width=2.0):
        self.out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{self.c[fill]}" stroke="{self.c[stroke]}" '
                        f'stroke-width="{width}"/>')

    def polyline(self, points, color, width):
        self.out.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in points)}" fill="none" '
                        f'stroke="{self.c[color]}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>')

    def path_(self, d, arrow=False):
        self.out.append(f'<path d="{d}" fill="none" stroke="{self.c["line"]}" stroke-width="1.5"'
                        f'{" marker-end=" + chr(34) + "url(#arrow)" + chr(34) if arrow else ""}/>')

    def save(self):
        self.path.write_text('\n'.join([*self.out, '</svg>', '']), encoding='utf-8', newline='\n')
        print(self.path.relative_to(ROOT).as_posix())


def flow(theme: str) -> None:
    f = Svg('flow', theme, 300, 'From public data to data-center risk',
            'Outage history, weather forecasts and storm radar feed a GRU network and XGBoost trees. Their blend forecasts '
            'outages for 48 hours and 6 hours, and each forecast becomes a supply risk for four power architectures.')
    f.out.append(f'<defs><marker id="arrow" markerWidth="9" markerHeight="8" refX="8" refY="4" orient="auto" '
                 f'markerUnits="userSpaceOnUse"><path d="M0,0 L9,4 L0,8 Z" fill="{f.c["line"]}"/></marker></defs>')
    f.path_('M176,84 H200 Q208,84 208,92 V148 Q208,156 216,156')
    f.path_('M176,228 H200 Q208,228 208,220 V164 Q208,156 216,156')
    for d in ('M176,156 H250', 'M428,156 H470', 'M620,156 H662'):
        f.path_(d, arrow=True)
    for x, s in ((24, 'Public data'), (256, 'Models'), (476, 'Outage forecast'), (668, 'Data-center risk')):
        f.text(x, 32, s, 'muted', 13, 600)
    for y, name, sub in ((56, 'Outage history', 'every 15 minutes'), (128, 'Weather forecast', 'next 48 hours'),
                         (200, 'Storm radar', 'last 24 hours')):
        f.box(24, y, 152, 56, 'blue_fill', 'blue')
        f.text(38, y + 24, name, size=15, weight=600)
        f.text(38, y + 42, sub, 'muted')
    f.box(256, 48, 172, 216, 'none', 'border', radius=12)
    for y, name, sub, color in ((60, 'GRU network', 'reads 7-day history', 'violet'),
                                (152, 'XGBoost trees', 'add storm radar', 'orange')):
        f.box(268, y, 148, 60, f'{color}_fill', color)
        f.text(282, y + 26, name, size=15, weight=600)
        f.text(282, y + 45, sub, 'muted')
    f.text(342, 142, '+', 'muted', 18, 600, 'middle')
    f.text(342, 240, 'blended, fixed weights', 'muted', anchor='middle')
    f.box(476, 92, 144, 128, 'bg', 'ink', 1.6, 10)
    f.text(492, 122, '48 hours', size=17, weight=600)
    f.text(492, 140, 'every hour', 'muted')
    f.line(492, 156, 604, 156, 'grid')
    f.text(492, 182, '6 hours', size=17, weight=600)
    f.text(492, 200, 'every 5 minutes', 'muted')
    f.box(668, 92, 148, 128, 'green_fill', 'green', 1.6, 10)
    f.text(684, 126, '0 to 1', size=17, weight=600)
    f.text(684, 146, 'supply risk for', 'muted')
    f.text(684, 163, '4 power designs', 'muted')
    for i in range(4):
        f.out.append(f'<rect x="{684 + i * 30}" y="184" width="22" height="16" rx="3" fill="{f.c["green"]}" fill-opacity="0.75"/>')
    f.text(24, 286, 'Models only see data that was available when the forecast was issued.', 'muted', 13)
    f.save()


def score_rows() -> list[tuple[str, str, Decimal, Decimal]]:
    """Persistence and ensemble score of every (task, 2025 window), rounded to two decimals as in the README text."""
    report = json.loads((ROOT / 'artifacts' / 'runs' / 'benchmark.json').read_text(encoding='utf-8'))['evaluations']
    rows = []
    for task, horizon in (('A', '48 hours ahead'), ('B', '6 hours ahead')):
        for key, window in (('frozen_2025_jun_aug', 'June–August*'), ('frozen_2025_rest', 'Other nine months')):
            t = report[key]['tasks'][task]
            rows.append((horizon, window, *(Decimal(f'{t[m]["score"]:.2f}') for m in ('persistence', 'model'))))
    return rows


def scores(theme: str) -> None:
    rows = score_rows()
    f = Svg('scores', theme, 292, 'Challenge score against a no-change forecast',
            'Challenge score on 2025 data, no-change forecast to this model. '
            + '; '.join(f'{h}, {w.rstrip("*")}: {b} to {m}' for h, w, b, m in rows) + '.')
    x = lambda v: 300 + (float(v) - 30) / 50 * 444
    f.text(24, 32, 'Better than “nothing will change” on both tasks', size=18, weight=600)
    for v in range(30, 81, 10):
        f.line(x(v), 70, x(v), 238, 'grid')
        f.text(x(v), 256, v, 'muted', 12, anchor='middle')
    f.text(x(rows[0][2]), 66, 'No change', 'muted', weight=600, anchor='middle')
    f.text(x(rows[0][3]), 66, 'This model', 'model', weight=600, anchor='middle')
    f.text(816, 66, 'Gain', 'muted', weight=600, anchor='end')
    for i, (y, (horizon, window, base, model)) in enumerate(zip((92, 128, 184, 220), rows)):
        if i % 2 == 0:
            f.text(24, y + 5, horizon, size=14.5, weight=600)
        f.text(284, y + 5, window, 'muted', 13, anchor='end')
        f.line(x(base), y, x(model), y, 'model', 5, ' stroke-opacity="0.35"')
        f.dot(x(base), y, 6, 'bg', 'line')
        f.dot(x(model), y, 6, 'model', 'model')
        f.text(x(base) - 13, y + 4.5, base, 'muted', 13, anchor='end', halo=True)
        f.text(x(model) + 14, y + 4.5, model, size=13.5, weight=600, halo=True)
        f.text(816, y + 5, f'{(model - base).quantize(Decimal("0.1"), ROUND_HALF_UP):+}', 'model', 15, 600, 'end')
    f.text(24, 282, 'Challenge score, 0–100, higher is better; axis starts at 30. * Also used to select the model.', 'muted')
    f.save()


def storm_data(predictions: Path, inputs: Path) -> tuple[list, list, int]:
    """Observed outage share and the 48-hour forecast issued 27 June 2025, 00 UTC, for Wayne County (Detroit)."""
    import polars as pl
    county = pl.col('county_fips') == '26163'
    start, issue, end = (datetime(2025, 6, d, h, tzinfo=timezone.utc) for d, h in ((26, 12), (27, 0), (29, 0)))
    served = pl.read_parquet(inputs / 'mcc/MCC.parquet').filter(county)['total_customers'][0]
    seen = (pl.read_parquet(inputs / 'eaglei/eaglei_outages.parquet')
            .filter(county & pl.col('timestamp').is_between(start, end)).sort('timestamp'))
    made = (pl.scan_csv(predictions, infer_schema_length=0)
            .filter((pl.col('task_id') == 'A') & (pl.col('architecture_id') == 'ARC01') & county)
            .with_columns(pl.col('issue_time', 'target_time').str.to_datetime(time_zone='UTC'), pl.col('predicted_x').cast(pl.Float64))
            .filter(pl.col('issue_time') == issue).sort('target_time').collect())
    observed = [(t.timestamp(), n / served) for t, n in zip(seen['timestamp'], seen['customers_out'])]
    return observed, [(t.timestamp(), v) for t, v in zip(made['target_time'], made['predicted_x'])], served


def storm(theme: str, observed: list, forecast: list, served: int) -> None:
    (t_obs, top_obs), (t_fc, top_fc) = (max(s, key=lambda r: r[1]) for s in (observed, forecast))
    f = Svg('storm', theme, 400, 'A Detroit storm, forecast one day ahead',
            f'Share of customers without power in Wayne County, 26 to 29 June 2025, log scale. The forecast issued on 27 June rises '
            f'above the data-center risk thresholds but peaks at {top_fc:.2%}; the observed peak is {top_obs:.1%}.')
    left, right, top, bottom = 64, 712, 84, 352
    day = lambda d, h=0: datetime(2025, 6, d, h, tzinfo=timezone.utc).timestamp()
    lo, hi = 5e-5, 0.05
    x = lambda t: left + (t - day(26, 12)) / (day(29) - day(26, 12)) * (right - left)
    y = lambda v: bottom - math.log(max(v, lo) / lo) / math.log(hi / lo) * (bottom - top)
    f.text(24, 32, 'A Detroit storm, forecast one day ahead', size=18, weight=600)
    f.text(24, 54, 'Customers without power, Wayne County, June 2025 (log scale)', 'muted', 13)
    for v, label in ((1e-4, '0.01%'), (1e-3, '0.1%'), (1e-2, '1%')):
        f.line(left, y(v), right, y(v), 'grid')
        f.text(left - 8, y(v) + 4, label, 'muted', 12, anchor='end')
    f.out.append(f'<rect x="{left}" y="{y(RISK_BAND[1]):.1f}" width="{right - left}" height="{y(RISK_BAND[0]) - y(RISK_BAND[1]):.1f}" '
                 f'fill="{f.c["band"]}" fill-opacity="{f.c["band_opacity"]}"/>')
    middle = y(math.sqrt(RISK_BAND[0] * RISK_BAND[1]))
    f.text(right + 8, middle - 3, 'Data-center', 'band_text', weight=600)
    f.text(right + 8, middle + 13, 'risk threshold', 'band_text', weight=600)
    f.line(left, bottom, right, bottom, 'muted')
    for d in (27, 28, 29):
        f.line(x(day(d)), bottom, x(day(d)), bottom + 5, 'muted')
        f.text(x(day(d)), bottom + 22, f'{d} June', 'muted', 12, anchor='end' if d == 29 else 'middle')
    f.line(x(day(27)), top - 4, x(day(27)), bottom, 'model', 1.2, ' stroke-dasharray="3,4"')
    f.text(x(day(27)) + 8, top + 8, 'Forecast issued', 'model', weight=600)
    f.polyline([(x(t), y(v)) for t, v in observed], 'ink', 2)
    f.polyline([(x(t), y(v)) for t, v in forecast], 'model', 3)
    f.dot(x(t_obs), y(top_obs), 4.5, 'ink', 'bg')
    f.dot(x(t_fc), y(top_fc), 4.5, 'model', 'bg')
    f.text(x(t_obs) + 44, y(top_obs) - 2, f'Actual: peak {top_obs:.1%}', size=13, weight=600)
    f.text(x(t_obs) + 44, y(top_obs) + 15, f'about {round(top_obs * served, -2):,.0f} customers', 'muted', 12)
    f.text(x(day(28, 10)), y(0.0024) - 15, f'Forecast: peak {top_fc:.2%}', 'model', 13, 600)
    f.save()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--storm', action='store_true', help='also draw the storm figure from the predictions and the inputs')
    p.add_argument('--predictions', type=Path, default=ROOT / 'out' / 'predictions.csv')
    p.add_argument('--inputs', type=Path, default=ROOT / 'data' / 'inputs' / 'input_2025')
    a = p.parse_args()
    data = storm_data(a.predictions, a.inputs) if a.storm else None
    for theme in THEMES:
        flow(theme)
        scores(theme)
        if data:
            storm(theme, *data)


if __name__ == '__main__':
    main()
