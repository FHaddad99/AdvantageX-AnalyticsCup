"""Assemble the AX8B viewer page from the AX7F page frame. Usage: python make_page.py ROOT OUT"""
import sys, pathlib, json
root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
old = (root / 'AdvantageX_AX7F/viewer/viewer_page.html').read_text()
i = old.find('<div class="ax">'); j = old.find('<script', i); k = old.find('window.AXV=')
css = """<style>
.ax .vx-sb{display:flex;align-items:center;justify-content:center;gap:12px;background:#111;color:#fff;border-radius:8px;padding:6px 12px;margin-bottom:6px;font-variant-numeric:tabular-nums;flex-wrap:wrap}.ax .vx-sb .tm{font-size:12px;opacity:.85;max-width:160px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.ax .vx-sb .sc{font-size:20px;font-weight:800;letter-spacing:.02em}.ax .vx-sb .pd{font-size:12px;border:1px solid rgba(255,255,255,.35);border-radius:4px;padding:1px 6px}.ax .vx-sb .gc{font-size:18px;font-weight:700;color:#ffb020;min-width:58px;text-align:center}.ax .vx-sb small{flex-basis:100%;text-align:center;font-size:10px;opacity:.6;margin-top:-2px}
.ax .vx-advstrip{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:2px 0 8px;font-size:12px}.ax .vx-slab{font-weight:600;margin-right:2px}.ax .vx-wchip{border:1px solid var(--color-border-line);background:transparent;color:var(--color-fg);border-radius:999px;padding:2px 10px;cursor:pointer;font-size:12px}.ax .vx-wchip span{color:var(--color-fg-muted)}.ax .vx-wchip.now{border-color:var(--color-warn);box-shadow:inset 0 0 0 1px var(--color-warn)}.ax .vx-wend{margin-left:auto}
.ax .vx-bdpanel .vx-bdcard{box-shadow:none;max-height:none;width:auto;margin-top:4px;padding:12px 14px}.ax .vx-bdpanel .vx-bdhd .cap{margin-right:auto}.ax .vx-bdpanel .vx-bdhd b{flex:0 1 auto}.ax .vx-bdpanel .vx-bdtot .n{font-size:24px}.ax .vx-bdpanel .vx-bdrow{grid-template-columns:150px 1fr 56px 34px}
.ax .vx-pchips{display:flex;flex-wrap:wrap;gap:6px;margin:2px 0 6px}.ax .vx-pchip{display:flex;align-items:center;gap:6px;border:1px solid var(--color-border-line);background:transparent;color:var(--color-fg);border-radius:999px;padding:3px 10px;cursor:pointer;font-size:12px}.ax .vx-pchip.on{border-color:var(--color-fg);box-shadow:inset 0 0 0 1px var(--color-fg);font-weight:600}
.ax .vx-bd{position:fixed;inset:0;background:rgba(0,0,0,.35);display:flex;align-items:center;justify-content:center;z-index:50;padding:16px}
.ax .vx-bdcard{background:var(--color-panel,#fff);color:var(--color-fg);border:1px solid var(--color-border-line);border-radius:12px;box-shadow:0 12px 40px rgba(0,0,0,.25);width:min(640px,100%);max-height:92vh;overflow:auto;padding:16px 18px}
.ax .vx-bdhd{display:flex;align-items:center;gap:8px;font-size:16px}.ax .vx-bdhd b{flex:1}.ax .vx-bdsw{width:14px;height:14px;border-radius:3px;display:inline-block}
.ax .vx-bdnav,.ax .vx-bdx{border:1px solid var(--color-border-line);background:transparent;color:var(--color-fg);border-radius:6px;width:28px;height:28px;cursor:pointer;font-size:16px;line-height:1}
.ax .vx-bdtabs{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0 8px}.ax .vx-bdtab{border:1px solid var(--color-border-line);background:transparent;color:var(--color-fg);border-radius:8px;padding:4px 10px;cursor:pointer;text-align:left;display:flex;flex-direction:column;font-size:12px}
.ax .vx-bdtab small{color:var(--color-fg-muted);font-size:11px}.ax .vx-bdtab.on{border-color:var(--color-fg);box-shadow:inset 0 0 0 1px var(--color-fg);font-weight:600}
.ax .vx-bdtot{margin:6px 0 4px}.ax .vx-bdtot .n{font-size:28px;font-weight:700;font-variant-numeric:tabular-nums}
.ax .vx-bdeq{display:flex;flex-wrap:wrap;align-items:center;gap:5px;margin:4px 0 12px;font-size:12.5px}.ax .vx-bdeq .op{color:var(--color-fg-muted);font-weight:700}
.ax .vx-bdeq .chip{border-radius:999px;padding:2px 9px;font-variant-numeric:tabular-nums}.ax .vx-bdeq .pos{background:rgba(43,138,62,.14);color:#2b8a3e}.ax .vx-bdeq .neg{background:rgba(198,40,40,.12);color:#c62828}.ax .vx-bdeq .tot{border:1px solid var(--color-fg);font-weight:700}
.ax .vx-bdrow{display:grid;grid-template-columns:190px 1fr 60px 38px;align-items:center;gap:10px;padding:6px 0;border-top:1px solid var(--color-border-line)}.ax .vx-bdrow.zero{opacity:.5}
.ax .vx-bdrow .lb{display:flex;flex-direction:column}.ax .vx-bdrow .lb small{color:var(--color-fg-muted);font-size:11px;line-height:1.25}
.ax .vx-bdrow .tr{position:relative;height:14px;background:var(--cds-chart-grid);border-radius:7px}.ax .vx-bdrow .tr .mid{position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:var(--color-fg-muted)}
.ax .vx-bdrow .tr .f{position:absolute;top:0;bottom:0;border-radius:7px}.ax .vx-bdrow .tr .f.neg{background:#c62828;opacity:.75}
.ax .vx-bdrow .vv{text-align:right;font-weight:700;font-variant-numeric:tabular-nums}.ax .vx-bdrow .sh{text-align:right;color:var(--color-fg-muted);font-size:12px;font-variant-numeric:tabular-nums}
.ax .vx-bdft{margin-top:10px}.ax table tbody tr.sel{box-shadow:inset 3px 0 0 var(--color-fg);font-weight:600}
@media (max-width:560px){.ax .vx-bdrow{grid-template-columns:120px 1fr 52px}.ax .vx-bdrow .sh{display:none}}
.ax .vx-more{margin:4px 0 8px}
.ax .vx-more summary{cursor:pointer;font-size:var(--cds-font-size-caption);color:var(--color-fg-muted)}
.ax .vx-more p{font-size:var(--cds-font-size-caption);max-width:70ch}
.ax header .lede{margin-bottom:2px}
.ax .vx-tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px;margin:8px 0}
.ax .vx-tile{border:1px solid var(--color-border-line);border-radius:8px;padding:6px 10px;background:var(--color-panel)}
.ax .vx-tile.hot{border-color:var(--color-warn);box-shadow:inset 3px 0 0 var(--color-warn)}
.ax .vx-val{font-size:1.15em;font-weight:600;font-variant-numeric:tabular-nums}
.ax table tbody tr:hover{background:var(--cds-chart-grid)}
.ax .vx-lineup ul{list-style:none;margin:4px 0 12px;padding:0}
.ax .vx-lineup li{display:flex;align-items:center;gap:8px;padding:3px 6px;border-radius:6px;font-size:var(--cds-font-size-caption)}
.ax .vx-lineup li.hb .vx-num{box-shadow:0 0 0 2px var(--color-panel),0 0 0 4px var(--color-fg)}.ax .vx-lineup li.sel{outline:2px solid var(--selc);background:color-mix(in srgb,var(--selc) 18%,transparent);font-weight:600}
.ax .vx-num{display:inline-block;min-width:24px;text-align:center;border-radius:999px;color:#fff;font-weight:700;font-variant-numeric:tabular-nums;padding:1px 4px}
.ax .vx-dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
.ax .vx-team{margin-top:4px}
.ax .vx-lineup li .vx-nm{flex:1;min-width:0}
.ax .vx-vabar{position:relative;display:inline-block;width:44px;height:8px;background:var(--cds-chart-grid);border-radius:4px;overflow:hidden}
.ax .vx-vabar i{position:absolute;top:0;bottom:0;width:0}
.ax .vx-va{min-width:40px;text-align:right;font-variant-numeric:tabular-nums;font-weight:600}
.ax .vx-pc{display:inline-block;width:8px;height:8px;border-radius:2px}
.ax .vx-tag{font-size:var(--cds-font-size-caption);font-weight:500;border:1px solid var(--color-border-line);border-radius:999px;padding:1px 8px;margin-left:6px;vertical-align:middle}
.ax .vx-split{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:16px;align-items:start}
@media (max-width:760px){.ax .vx-split{grid-template-columns:1fr}}
.ax .vx-lineup{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.ax .vx-tiles-sm{grid-template-columns:repeat(3,minmax(0,1fr));margin-top:0}
.ax .vx-split{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}
.ax .vx-tiles-sm .vx-val{font-size:1em}
.ax .vx-result{display:flex;align-items:baseline;gap:10px;min-height:38px;padding:6px 12px;border-radius:8px;color:#fff;visibility:hidden;margin-bottom:6px}
.ax .vx-result.show{visibility:visible}
.ax .vx-result b{font-size:1.4em;letter-spacing:.02em}
.ax .vx-result{flex-wrap:wrap}
.ax .vx-result span{font-size:var(--cds-font-size-caption)}
.ax .vx-result i{flex-basis:100%;font-style:normal;font-size:var(--cds-font-size-caption);opacity:.95}
.ax .vx-feed{list-style:none;margin:4px 0 10px;padding:0;max-height:260px;overflow:auto}
.ax .vx-feed li{display:flex;flex-wrap:wrap;opacity:.6;gap:8px;padding:3px 6px;border-bottom:1px solid var(--color-border-line);font-size:var(--cds-font-size-caption);cursor:pointer}
.ax .vx-feed li.past{opacity:1}
.ax .vx-feed li.now{background:var(--cds-chart-grid)}
.ax .vx-feed li .res{margin-left:auto}
.ax .vx-spoil{display:inline-flex;align-items:center;gap:4px;cursor:pointer}
.ax .vx-feed li b{min-width:92px}
.ax .vx-feed li .cap{min-width:40px}
</style>
"""
here = pathlib.Path(__file__).resolve().parent
page = old[:i] + css + (here / 'body.html').read_text() + old[j:k] + (here / 'draws.js').read_text() + '\n</script>\n'
(out / 'viewer_page.html').write_text(page)
D = json.loads((root / 'AdvantageX_AX8B/viewer_data.json').read_text())
CS = json.loads((root / 'AdvantageX_AX8J/clock_score.json').read_text())
GCI = {(r['play'], r['i']): r['gc'] for r in CS['states']}; SCP = {r['play']: r for r in CS['plays']}
for r in D['states']: r['gc'] = GCI[(r['play'], r['i'])]
for p in D['plays']: p['off_score'] = SCP[p['play']]['off_score']; p['def_score'] = SCP[p['play']]['def_score']
meta = dict(stage='AX8B', prereg_sha256=D['prereg_sha256'])
(out / 'plays.json').write_text(json.dumps(dict(rows=D['plays'], meta=meta), separators=(',', ':')))
(out / 'states.json').write_text(json.dumps(dict(rows=D['states'], meta=meta), separators=(',', ':')))
VA = json.loads((root / 'AdvantageX_AX8H/va_viewer.json').read_text())
PT = {(r['play'], r['i']): r['c'] for r in json.loads((root / 'AdvantageX_AX8I/va_parts.json').read_text())['rows']}
for r in VA['rows']: r['c'] = PT[(r['play'], r['i'])]
(out / 'va.json').write_text(json.dumps(dict(rows=VA['rows'], meta=dict(stage='AX8I', model=VA['model'], kept=VA['kept'])), separators=(',', ':')))
print(len(page), (out / 'states.json').stat().st_size)
