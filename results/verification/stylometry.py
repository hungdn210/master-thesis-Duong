"""Stylometric analysis of PAPER.md prose: sentence length stats, transition-word
frequency, em-dash/semicolon frequency, and simple rhetorical-template detection,
computed PER SECTION (## headers) to find sections that read as uniform/AI-like."""
import re
import statistics as st

text = open("PAPER.md").read()

# Split into ## sections (major sections only, not ###)
parts = re.split(r'\n## ', text)
sections = {}
for p in parts[1:]:
    title, _, body = p.partition('\n')
    sections[title.strip()] = body

def strip_markup(body):
    # remove code blocks / equations / tables / headers
    body = re.sub(r'\$\$.*?\$\$', ' ', body, flags=re.S)
    body = re.sub(r'\$[^$]*\$', ' ', body)
    body = re.sub(r'^\|.*\|$', '', body, flags=re.M)
    body = re.sub(r'^#{1,4}\s.*$', '', body, flags=re.M)
    body = re.sub(r'`[^`]*`', '', body)
    body = re.sub(r'\*\*|\*', '', body)
    return body

def sentences(body):
    body = strip_markup(body)
    # naive sentence splitter on . ! ? followed by space+capital, avoiding common abbrevs
    body = re.sub(r'\s+', ' ', body).strip()
    # split on . ! ? that are followed by a space and then a capital letter or end
    raw = re.split(r'(?<=[.!?])\s+(?=[A-Z(])', body)
    return [s for s in raw if len(s.split()) > 2]

print(f"{'Section':45} {'nSent':>6} {'meanLen':>8} {'sdLen':>7} {'emdash':>7} {'semic':>6} {'triplet':>8}")
for title, body in sections.items():
    sents = sentences(body)
    lens = [len(s.split()) for s in sents]
    if len(lens) < 2:
        continue
    mean_len = st.mean(lens)
    sd_len = st.stdev(lens)
    emdash = body.count('—')
    semic = body.count(';')
    # crude triplet detector: ", X, Y, and Z" patterns or "A, B, and C" with 3 items
    triplet = len(re.findall(r',\s+\w[^,;.]{2,20},\s+and\s+\w', body))
    print(f"{title[:45]:45} {len(sents):6d} {mean_len:8.1f} {sd_len:7.1f} {emdash:7d} {semic:6d} {triplet:8d}")
