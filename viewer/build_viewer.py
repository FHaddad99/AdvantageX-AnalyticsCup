"""Build viewer/index.html, a self-contained AdvantageX viewer, from the checkpoint outputs.
Usage (from the repository root): python viewer/build_viewer.py
Runs the viewer's own page assembler (checkpoint/AdvantageX_AX8B/viewer/make_page.py), then embeds its
three data files, D3 (ISC) and a small stand-in for the hosting runtime so the page works offline."""
import json, pathlib, subprocess, sys, tempfile
here = pathlib.Path(__file__).resolve().parent; root = here.parent / 'checkpoint'
with tempfile.TemporaryDirectory() as td:
    td = pathlib.Path(td)
    subprocess.run([sys.executable, str(root / 'AdvantageX_AX8B/viewer/make_page.py'), str(root), str(td)], check=True, stdout=subprocess.DEVNULL)
    page = (td / 'viewer_page.html').read_text()
    data = {k: json.loads((td / f'{k}.json').read_text())['rows'] for k in ('plays', 'states', 'va')}
d3 = (here / 'vendor/d3.v7.9.2.min.js').read_text()
theme = """:root{color-scheme:dark;--color-fg:#ececec;--color-fg-muted:#a3a3a3;--color-panel:#1f1f1e;--color-border-line:#3a3a38;--color-warn:#ff922b;--color-ok:#51cf66;--color-bad:#ff6b6b;
--cds-chart-grid:#333331;--cds-chart-muted:#7a7a7a;--cds-chart-reference:#8f8f8f;--cds-border:#3a3a38;--cds-text-secondary:#a3a3a3;--cds-surface-popover:#2a2a28;--cds-shadow-popover:0 6px 24px rgba(0,0,0,.5);
--font-anthropic-sans:system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;--font-anthropic-serif:Georgia,"Times New Roman",serif;
--cds-font-size-title:26px;--cds-font-size-heading:19px;--cds-font-size-body:15px;--cds-font-size-caption:12.5px;--cds-font-weight-medium:600;
--cds-gap-xs:4px;--cds-gap-sm:8px;--cds-gap-md:12px;--cds-gap-lg:16px;--cds-gap-xl:24px;--cds-pad-lg:16px;--cds-radius:8px}
body{margin:0;padding:16px;background:var(--color-panel);color:var(--color-fg);font-family:var(--font-anthropic-sans)}"""
shim = ("const DATA=" + json.dumps(data, separators=(',', ':')) + ";const draws={};"
        "window.dash={colors:['#2b8a3e','#d9480f','#1971c2','#ae3ec9'],data:id=>DATA[id]?{status:'ok',data:DATA[id]}:{status:'missing',data:[]},"
        "draw(name,fn){if(fn===undefined){(draws[name]||[]).forEach(f=>f());return;}const els=[...document.querySelectorAll('[data-draw=\"'+name+'\"]')];"
        "draws[name]=els.map(el=>()=>{try{if(typeof fn==='function')fn(el);else{if(!el.__m){el.replaceChildren();el.__m=fn.mount(el);}fn.update&&fn.update(el,el.__m);}}catch(e){console.error(name,e)}});},"
        "onData(f){f()},calc(){},params:()=>({}),setParams(){},setLink(){}};")
html = ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>AdvantageX viewer</title><style>' + theme + '</style></head><body>\n<script>' + d3 + '</script>\n<script>' + shim + '</script>\n'
        + page + '\n<script>setTimeout(()=>{Object.values(draws).forEach(a=>a.forEach(f=>f()));},30)</script>\n</body></html>\n')
(here / 'index.html').write_text(html); print(f'wrote {here / "index.html"} ({len(html) / 1e6:.1f} MB)')
