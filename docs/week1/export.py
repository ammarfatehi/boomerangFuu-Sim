"""Bundle the wiki into one offline file. Usage: python3 docs/week1/export.py DEST.html"""
import base64
from pathlib import Path
import sys

assets = Path(__file__).resolve().parent
source = assets.parent / 'index.html'
target = Path(sys.argv[1]).resolve()
if target == source:
    raise SystemExit('Choose an output path other than docs/index.html')
html = source.read_text(encoding='utf-8')
html = html.replace('<link rel="stylesheet" href="week1/wiki.css">', '<style>'+ (assets/'wiki.css').read_text(encoding='utf-8')+'</style>')
html = html.replace('<script defer src="week1/league.js"></script>', '')
html = html.replace('</body>', '<script>'+ (assets/'league.js').read_text(encoding='utf-8')+'</script></body>')

def uri(name, kind):
    return 'data:image/'+kind+';base64,'+base64.b64encode((assets/name).read_bytes()).decode()

html = html.replace('src="week1/duel.jpg"', 'src="'+uri('duel.jpg','jpeg')+'"')
for name in ('rooms','enclosed','maze'):
    image = uri(name+'.svg','svg+xml')
    html = html.replace('src="week1/'+name+'.svg"', 'src="'+image+'"')
    html = html.replace('id="planMap"', f'id="planMap" data-{name}="{image}"')
target.write_text(html, encoding='utf-8')
