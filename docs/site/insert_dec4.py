"""4 Dec sync: insert the cycle page, the frame-class page and the second psych set into trellis_full.html (in place).
Fragments: frag_cycle.html (@@WALKTHROUGH@@ filled from frag_walkthrough.html if present), frag_frames.html, frag_psych2.html."""
import re
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
P = D / "trellis_full.html"
s = P.read_text(encoding="utf-8")
if 'data-page="cycle"' in s:
    sys.exit("already inserted")


def sub(text, old, new):
    if text.count(old) != 1:
        sys.exit("expected 1 of %r, found %d" % (old[:80], text.count(old)))
    return text.replace(old, new)


# nav: "How TRELLIS works" as item 2, later top-level numbers shift by one; "One turn of the cycle" under Results
nav0, nav1 = s.index('<nav class="toc"'), s.index("</nav>")
nav = s[nav0:nav1]
nav = re.sub(r'<span class="n">(\d+)</span>', lambda m: '<span class="n">%d</span>' % (int(m.group(1)) + (int(m.group(1)) >= 2)), nav)
nav = sub(nav, '<li><a href="#intro"><span class="n">1</span><span>Introduction</span></a></li>',
          '<li><a href="#intro"><span class="n">1</span><span>Introduction</span></a></li>\n'
          '    <li><a href="#cycle"><span class="n">2</span><span>How TRELLIS works</span></a></li>')
nav = sub(nav, '<li><a href="#controlled"><span class="n"></span><span>Controlled grammar</span></a></li>',
          '<li><a href="#controlled"><span class="n"></span><span>Controlled grammar</span></a></li>\n'
          '        <li><a href="#frames"><span class="n"></span><span>One turn of the cycle</span></a></li>')
s = s[:nav0] + nav + s[nav1:]

cyc = (D / "frag_cycle.html").read_text(encoding="utf-8")
wt = D / "frag_walkthrough.html"
cyc = sub(cyc, "@@WALKTHROUGH@@", wt.read_text(encoding="utf-8") if wt.exists() else '<p class="small">Being prepared.</p>')


def after_section(text, page, block):
    i = text.index('<section class="page" data-page="%s"' % page)
    j = text.index("</section>", i) + len("</section>")
    return text[:j] + "\n\n" + block.rstrip() + "\n" + text[j:]


s = after_section(s, "intro", cyc)
s = after_section(s, "controlled", (D / "frag_frames.html").read_text(encoding="utf-8"))
i = s.index('<section class="page" data-page="psych"')
j = s.index("</section>", i)
s = s[:j] + (D / "frag_psych2.html").read_text(encoding="utf-8") + s[j:]

# router: page order, titles, results group
s = sub(s, 'const ORDER = ["intro", "hierarchies",', 'const ORDER = ["intro", "cycle", "hierarchies",')
s = sub(s, '"r-stories", "controlled", "s-chess", "psych", "conclusion"', '"r-stories", "controlled", "frames", "s-chess", "psych", "conclusion"')
s = sub(s, 'const TITLES = { intro: "Introduction", ', 'const TITLES = { intro: "Introduction", cycle: "How TRELLIS works", frames: "Results: one turn of the cycle", ')
s = sub(s, 'results: ["results", "curves", "r-stories", "controlled", "s-chess", "psych"]', 'results: ["results", "curves", "r-stories", "controlled", "frames", "s-chess", "psych"]')

# introduction: dated note
note = ('<div class="note"><div class="note-head">4 December</div><p>New: <a href="#cycle">How TRELLIS works</a> follows one held-out '
        'sentence through the cycle of abstraction and composition with values read from memory; <a href="#frames">One turn of the cycle</a> '
        'reports frame classes (a controlled gain in semantic consistency on grammar 1) and the second turn on grammar 2; and '
        '<a href="#psych">Psychology</a> adds five grammar-learning studies, with the two clear failures located on the cycle.</p></div>\n  ')
s = sub(s, '<div class="note"><div class="note-head">1 December</div>', note + '<div class="note"><div class="note-head">1 December</div>')
P.write_text(s, encoding="utf-8")
print("ok", len(s))
