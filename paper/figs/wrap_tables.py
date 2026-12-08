r"""Turn each table environment in a generated .tex file into a macro named after its label,
so each table can be placed in its own section: \label{tab:full} -> \TabFull."""
import re, sys
src, out = sys.argv[1], sys.argv[2]
txt = open(src).read()
blocks = re.findall(r"(\\begin\{table\*?\}.*?\\end\{table\*?\})", txt, re.S)
defs = []
for b in blocks:
    lab = re.search(r"\\label\{tab:([A-Za-z0-9]+)\}", b).group(1)
    words = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}
    lab = "".join(words.get(ch, ch) for ch in lab)          # TeX command names may contain letters only
    name = "Tab" + lab[0].upper() + lab[1:]
    defs.append(f"\\newcommand{{\\{name}}}{{%\n{b}\n}}\n")
open(out, "w").write("% generated: one macro per table\n" + "\n".join(defs))
print(out, [re.search(r'newcommand\{\\\\(\w+)', d) and re.search(r'newcommand\{\\(\w+)', d).group(1) for d in defs])


# appendix layout: one column, each table exactly where it is placed ([H]), shrunk only if wider than the text
t = open(out).read()
t = t.replace(r"\begin{table*}[t]", r"\begin{table}[!htbp]").replace(r"\begin{table}[t]", r"\begin{table}[!htbp]")
t = t.replace(r"\end{table*}", r"\end{table}")
t = re.sub(r"\\resizebox\{\\(?:textwidth|columnwidth)\}\{!\}\{\\begin\{tabular\}", r"\\begin{adjustbox}{max width=\\textwidth}\\begin{tabular}", t)
t = t.replace("\\end{tabular}}", "\\end{tabular}\\end{adjustbox}")
open(out, "w").write(t)
