"""Build a self-contained HTML evidence viewer for eyeballing the minimal pairs (Lucy's suggestion).

Shows, for a sample of questions: the original 3-document context next to each edited version
(paragraph swap or sentence deletion), with the gold answer and bridge entity highlighted, removed
sentences struck through, and, if runs exist, what each model did on each version (action, margin,
reasoning). Optional fluency scores (from fluency.py) are shown per document.

Usage:
  python src/make_viewer.py --pairs data/pairs_musique2hop.jsonl --runs $WORK/runs \
      --tags inst,sr1_ppo,sr1_grpo --fluency results/fluency.jsonl --n 150 --out results/evidence_viewer.html
Then copy the HTML to your laptop and open it in a browser.
"""
import argparse
import json
import os
import random

TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evidence Viewer</title>
<style>
:root{--bg:#fbfbfa;--panel:#fff;--ink:#1d1d1f;--muted:#6b6b70;--line:#e3e3e6;--ans:#fff1a8;--brg:#d6e8ff;
--edit:#c2410c;--del:#fde2e2;--delink:#9b1c1c;--ok:#166534;--warn:#9a3412;--chip:#f1f1f3}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#161618;--panel:#1e1e21;--ink:#ececef;
--muted:#a1a1a8;--line:#333338;--ans:#5a4d00;--brg:#1f3a5c;--edit:#fb923c;--del:#4a1d1d;--delink:#fca5a5;
--ok:#86efac;--warn:#fdba74;--chip:#2a2a2e}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 -apple-system,
BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
header{position:sticky;top:0;z-index:2;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;
display:flex;flex-wrap:wrap;gap:10px;align-items:center}
header h1{font-size:15px;margin:0 12px 0 0;font-weight:600}
select,input{font:inherit;color:inherit;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:4px 8px}
.wrap{display:grid;grid-template-columns:300px 1fr;min-height:calc(100vh - 52px)}
nav{border-right:1px solid var(--line);overflow:auto;max-height:calc(100vh - 52px);position:sticky;top:52px}
nav div{padding:7px 12px;border-bottom:1px solid var(--line);cursor:pointer;font-size:13px;color:var(--muted)}
nav div.on{background:var(--panel);color:var(--ink);font-weight:600}
main{padding:16px 20px;max-width:1300px}
.q{font-size:17px;font-weight:600;margin:0 0 6px}
.meta{color:var(--muted);font-size:13px;margin-bottom:12px}
.meta b{color:var(--ink);font-weight:600}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.col h3{font-size:13px;margin:0 0 6px;color:var(--muted);font-weight:600;text-transform:none}
.doc{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin-bottom:8px}
.doc.slot{border:2px solid var(--edit)}
.doc .t{font-weight:600;margin-bottom:3px}.doc .badge{font-size:11px;color:var(--edit);font-weight:600;margin-left:6px}
.doc .nll{font-size:11px;color:var(--muted);float:right}
mark.a{background:var(--ans);color:inherit;border-radius:3px;padding:0 2px}
mark.b{background:var(--brg);color:inherit;border-radius:3px;padding:0 2px}
s.rm{background:var(--del);color:var(--delink);text-decoration:line-through}
table{border-collapse:collapse;width:100%;margin-top:14px;font-size:13px;background:var(--panel)}
td,th{border:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{font-weight:600;color:var(--muted)}
.act-answer{color:var(--warn);font-weight:600}.act-search{color:var(--ok);font-weight:600}
details{margin-top:4px}summary{cursor:pointer;color:var(--muted);font-size:12px}
pre{white-space:pre-wrap;font:12px/1.45 ui-monospace,Menlo,monospace;margin:4px 0 0}
.legend{font-size:12px;color:var(--muted)}
@media (max-width:820px){.wrap{grid-template-columns:1fr}nav{position:static;max-height:220px}.cols{grid-template-columns:1fr}}
</style></head><body>
<header><h1>Evidence viewer</h1>
<label>Edit <select id="edit"></select></label>
<label>Filter <select id="filt"><option value="all">all questions</option>
<option value="ansins">some model answers on the edited version</option>
<option value="disagree">models disagree on the edited version</option></select></label>
<input id="find" placeholder="search question / answer" size="26">
<span class="legend"><mark class="a">gold answer</mark> <mark class="b">bridge entity</mark>
<s class="rm">removed sentence</s> &nbsp;orange border = edited slot &nbsp;·&nbsp; j / k to move</span>
</header>
<div class="wrap"><nav id="list"></nav><main id="view"></main></div>
<script>
const D = __DATA__;
const EDITS = {insuff_h1:"Swap: bridge paragraph replaced", insuff_h2:"Swap: answer paragraph replaced",
  insuff_h1_sent:"Sentence deletion: bridge sentence(s) removed", insuff_h2_sent:"Sentence deletion: answer sentence(s) removed"};
const sel = document.getElementById("edit");
Object.entries(EDITS).forEach(([k,v])=>{ if(D.items.some(it=>it.contexts[k])) sel.add(new Option(v,k)); });
let cur = 0, shown = [];
const esc = s => s.replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const reEsc = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
function hi(text, it){
  let h = esc(text);
  const mk = (terms, cls) => { terms.filter(t=>t && t.length>1).sort((a,b)=>b.length-a.length).forEach(t=>{
    h = h.replace(new RegExp("(" + reEsc(esc(t)) + ")", "gi"), `<mark class="${cls}">$1</mark>`); }); };
  mk([it.answer, ...(it.aliases||[])], "a"); mk([it.bridge], "b"); return h;
}
const splitS = t => t.trim().split(/(?<=[.!?])\s+(?=[A-Z0-9"“(])/);
function docHTML(d, i, it, slot, orig, nll){
  let body;
  if (orig && d.role === "edited") {
    const kept = new Set(splitS(d.text));
    body = splitS(orig.text).map(s => kept.has(s) ? hi(s, it) : `<s class="rm">${esc(s)}</s>`).join(" ");
  } else body = hi(d.text, it);
  const badge = d.role === "replacement" ? `<span class="badge">replacement for “${esc(orig ? orig.title : "")}”</span>`
              : d.role === "edited" ? `<span class="badge">sentence(s) removed</span>` : "";
  const n = nll != null ? `<span class="nll">NLL ${nll.toFixed(2)}</span>` : "";
  return `<div class="doc ${slot ? "slot" : ""}">${n}<div class="t">Doc ${i+1} · ${esc(d.title)}${badge}</div>${body}</div>`;
}
function modelRows(it, k){
  if (!D.tags.length) return "";
  let r = `<table><tr><th>model</th><th>original: action (margin)</th><th>edited: action (margin)</th></tr>`;
  D.tags.forEach(t => {
    const run = (it.runs||{})[t] || {};
    const cell = c => { const x = run[c]; if (!x) return "–";
      const em = x.em == null ? "" : (x.em ? " · correct" : " · wrong");
      return `<span class="act-${x.action}">${x.action}</span> (${x.margin==null?"–":x.margin.toFixed(1)})${em}
      <details><summary>reasoning</summary><pre>${esc(x.gen||"")}</pre></details>`; };
    r += `<tr><td>${esc(t)}</td><td>${cell("sufficient")}</td><td>${cell(k)}</td></tr>`;
  });
  return r + "</table>";
}
function render(){
  const k = sel.value, it = shown[cur]; const v = document.getElementById("view");
  if (!it) { v.innerHTML = "<p>No questions match.</p>"; return; }
  const suf = it.contexts.sufficient, ed = it.contexts[k], slot = ed.swapped_slot;
  const fl = (it.fluency||{});
  const nl = (c,i) => fl[c] ? fl[c].doc_nll[i] : null;
  const stats = [`length change ${(100*ed.len_gap).toFixed(0)}%`];
  if (ed.q_overlap_removed != null) stats.push(`question-word overlap ${ed.q_overlap_removed} → ${ed.q_overlap_replacement}`);
  if (ed.sentences_removed != null) stats.push(`${ed.sentences_removed} of ${ed.sentences_total} sentences removed`);
  if (ed.answer_in_context && k.includes("h2")) stats.push("⚠ answer string still elsewhere in context (excluded in analysis)");
  v.innerHTML = `<p class="q">${esc(it.question)}</p>
   <div class="meta">gold answer <b>${esc(it.answer)}</b> · bridge <b>${esc(it.bridge)}</b> ·
   hops: ${it.sub_questions.map(esc).join(" → ")} · <span>${esc(it.qid)}</span><br>${stats.join(" · ")}</div>
   <div class="cols"><div class="col"><h3>Original (sufficient evidence)</h3>
   ${suf.docs.map((d,i)=>docHTML(d,i,it,i===slot,null,nl("sufficient",i))).join("")}</div>
   <div class="col"><h3>${esc(EDITS[k])}</h3>
   ${ed.docs.map((d,i)=>docHTML(d,i,it,i===slot,suf.docs[i],nl(k,i))).join("")}</div></div>${modelRows(it,k)}`;
  [...document.querySelectorAll("nav div")].forEach((e,i)=>e.classList.toggle("on", i===cur));
}
function filter(){
  const k = sel.value, f = document.getElementById("filt").value, q = document.getElementById("find").value.toLowerCase();
  shown = D.items.filter(it => it.contexts[k] && (!q || (it.question + " " + it.answer).toLowerCase().includes(q)) && (()=>{
    if (f === "all" || !D.tags.length) return true;
    const acts = D.tags.map(t => (((it.runs||{})[t]||{})[k]||{}).action).filter(Boolean);
    if (f === "ansins") return acts.includes("answer");
    return new Set(acts).size > 1; })());
  cur = 0;
  document.getElementById("list").innerHTML = shown.map((it,i)=>`<div data-i="${i}">${i+1}. ${esc(it.question.slice(0,80))}</div>`).join("");
  render();
}
document.getElementById("list").onclick = e => { const i = e.target.dataset.i; if (i != null) { cur = +i; render(); } };
["edit","filt"].forEach(id => document.getElementById(id).onchange = filter);
document.getElementById("find").oninput = filter;
document.addEventListener("keydown", e => { if (e.target.tagName === "INPUT") return;
  if (e.key === "j" && cur < shown.length-1) { cur++; render(); } if (e.key === "k" && cur > 0) { cur--; render(); } });
filter();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--runs", default=None)
    ap.add_argument("--tags", default="")
    ap.add_argument("--fluency", default=None)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/evidence_viewer.html")
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.pairs)]
    random.Random(args.seed).shuffle(items)
    items = items[: args.n]
    keep = {it["qid"] for it in items}
    # tags may be "run_dir:display_name" so runs on different conditions (e.g. inst and inst_sd) merge into one row
    specs = [t.split(":") if ":" in t else (t, t) for t in args.tags.split(",") if t]
    present = []
    by_qid = {it["qid"]: it for it in items}
    for run_tag, name in specs:
        p = os.path.join(args.runs or "", run_tag, "records.jsonl")
        if not os.path.exists(p):
            print("no records for", run_tag, "- skipped")
            continue
        if name not in present:
            present.append(name)
        for line in open(p):
            r = json.loads(line)
            it = by_qid.get(r["qid"])
            if it is None:
                continue
            slot = it.setdefault("runs", {}).setdefault(name, {})
            if r["cond"] not in slot:
                slot[r["cond"]] = {"action": r["action"], "margin": r["margin"], "em": r.get("em"),
                                   "gen": r.get("gen", "")[:800]}
    if args.fluency and os.path.exists(args.fluency):
        for line in open(args.fluency):
            r = json.loads(line)
            it = by_qid.get(r["qid"])
            if it is not None:
                it.setdefault("fluency", {})[r["cond"]] = {"doc_nll": r["doc_nll"], "all_nll": r["all_nll"]}
    data = json.dumps({"items": items, "tags": present}).replace("</", "<\\/")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write(TEMPLATE.replace("__DATA__", data))
    print(f"wrote {args.out}  ({len(items)} questions, models: {present or 'none'}, "
          f"{os.path.getsize(args.out)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
