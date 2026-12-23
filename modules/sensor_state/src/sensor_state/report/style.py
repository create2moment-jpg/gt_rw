"""The look of the page: system fonts, one accent grey, light and dark by the setting of the reader, print. No colour stands for a direction."""

CSS = """
:root { color-scheme: light dark; --bg: #fff; --text: #1d1d1f; --dim: #6e6e73; --line: #d2d2d7; --soft: #f5f5f7; --bar: #86868b; }
@media (prefers-color-scheme: dark) { :root { --bg: #1c1c1e; --text: #f5f5f7; --dim: #a1a1a6; --line: #3a3a3c; --soft: #2c2c2e; --bar: #98989d; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text); font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  font-variant-numeric: tabular-nums; -webkit-text-size-adjust: 100%; }
main { max-width: 860px; margin: 0 auto; padding: 40px 24px 64px; }
header { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 2px 24px; color: var(--dim); font-size: 13px; }
h1 { font-size: 30px; line-height: 1.2; font-weight: 650; letter-spacing: -0.01em; margin: 6px 0 4px; overflow-wrap: anywhere; }
h2 { font-size: 20px; line-height: 1.3; font-weight: 650; margin: 44px 0 12px; padding-top: 20px; border-top: 1px solid var(--line); }
h2 span { color: var(--dim); font-weight: 400; margin-right: 10px; }
h3 { font-size: 15px; font-weight: 650; margin: 26px 0 6px; }
h3 small { font-size: 13px; font-weight: 400; color: var(--dim); margin-left: 8px; }
p { margin: 0 0 10px; max-width: 96ch; }
.dim, .note { color: var(--dim); font-size: 13px; }
.banner { background: var(--soft); border-left: 3px solid var(--bar); border-radius: 6px; padding: 10px 14px; margin: 18px 0 0; max-width: none; }
dl { display: grid; grid-template-columns: 110px minmax(0, 1fr); gap: 5px 16px; margin: 0; }
dt { color: var(--dim); } dd { margin: 0; overflow-wrap: anywhere; }
.wide { overflow-x: auto; margin: 4px 0 10px; }
table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
th, td { padding: 6px 0 6px 14px; text-align: right; vertical-align: top; border-bottom: 1px solid var(--line); white-space: nowrap; }
th { color: var(--dim); font-weight: 500; font-size: 12.5px; vertical-align: bottom; }
th:first-child, td:first-child { padding-left: 0; text-align: left; white-space: normal; }
th.t, td.t { text-align: left; }
td small { display: block; color: var(--dim); font-size: 11.5px; line-height: 1.35; }
tr.all td { font-weight: 600; } tr.all td small { font-weight: 400; }
tr.sub td:first-child { padding-left: 14px; color: var(--dim); }
ol.spots { margin: 0; padding: 0 0 0 24px; } ol.spots li { margin: 0 0 12px; padding-left: 4px; } ol.spots li::marker { color: var(--dim); }
ol.spots b { font-weight: 600; } ol.spots span.l { display: block; font-size: 13.5px; color: var(--dim); } ol.spots span.l:first-of-type { color: var(--text); }
ul { margin: 0; padding-left: 18px; } li { margin: 0 0 6px; max-width: 96ch; }
footer { margin-top: 36px; padding-top: 14px; border-top: 1px solid var(--line); color: var(--dim); font-size: 13px; }
@media (max-width: 560px) { main { padding: 24px 16px 40px; } h1 { font-size: 25px; } dl { grid-template-columns: 1fr; gap: 0; } dd { margin-bottom: 8px; } }
@media print {
  :root { color-scheme: light; --bg: #fff; --text: #000; --dim: #555; --line: #ccc; --soft: #f3f3f3; --bar: #888; }
  @page { margin: 14mm; }
  body { font-size: 10pt; } main { max-width: none; padding: 0; } h1 { font-size: 19pt; } h2 { font-size: 13pt; margin-top: 20pt; padding-top: 10pt; }
  .wide { overflow: visible; } table { font-size: 8.5pt; } th { font-size: 8pt; } th, td { padding: 3pt 0 3pt 8pt; } td small { font-size: 7.5pt; }
  h2, h3 { break-after: avoid; } tr, li, .banner, tbody + tbody { break-inside: avoid; } p, li { max-width: none; } thead { display: table-header-group; }
}
"""
