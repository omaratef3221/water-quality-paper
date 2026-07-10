"""Fast parser: GGMN OpenDocument monitoring files -> monthly mean series.

Reads the per-well .ods files distributed by IGRAC's Global Groundwater
Monitoring Network (GGMN, https://ggmn.un-igrac.org), extracts the
'Date and Time' and 'Value' columns directly from content.xml (much faster
than a full spreadsheet engine), and aggregates to monthly means, mirroring
the aggregation used by the main pipeline (src/run_ggmn_pipeline.py).

Usage:
    python parse_ggmn_ods.py <input_dir_with_ods> <output_csv>

Output CSV columns: item_id, timestamp (YYYY-MM-01), observed
"""
import sys, os, csv, zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict

NS = {'table': 'urn:oasis:names:tc:opendocument:xmlns:table:1.0',
      'office': 'urn:oasis:names:tc:opendocument:xmlns:office:1.0',
      'text': 'urn:oasis:names:tc:opendocument:xmlns:text:1.0'}


def _cell_text(c):
    return ''.join(t.text or '' for t in c.iter('{%s}p' % NS['text']))


def parse_ods(fp):
    """Return [(date_str, value_str), ...] rows from one GGMN monitoring file."""
    with zipfile.ZipFile(fp) as z:
        root = ET.fromstring(z.read('content.xml'))
    rows_out = []
    for tbl in root.iter('{%s}table' % NS['table']):
        header = None
        date_i = val_i = None
        for row in tbl.iter('{%s}table-row' % NS['table']):
            cells = []
            for c in row.findall('{%s}table-cell' % NS['table']):
                rep = int(c.get('{%s}number-columns-repeated' % NS['table'], '1'))
                if rep > 50:
                    rep = 1
                dv = c.get('{%s}date-value' % NS['office'])
                v = c.get('{%s}value' % NS['office'])
                txt = dv if dv else (v if v is not None else _cell_text(c))
                cells.extend([txt] * rep)
            if not any(x.strip() for x in cells if x):
                continue
            if header is None:
                low = [x.strip().lower() for x in cells]
                if 'date and time' in low and 'value' in low:
                    header = low
                    date_i = low.index('date and time')
                    val_i = low.index('value')
                continue
            if date_i >= len(cells) or val_i >= len(cells):
                continue
            d, v = cells[date_i].strip(), cells[val_i].strip()
            if d and v:
                rows_out.append((d, v))
        if header:
            break
    return rows_out


def monthly_means(rows):
    agg = defaultdict(list)
    for d, v in rows:
        try:
            fv = float(v)
        except ValueError:
            continue
        m = d[:7]
        if len(m) == 7 and m[4] == '-':
            agg[m + '-01'].append(fv)
    return {k: sum(vs) / len(vs) for k, vs in agg.items()}


def main(indir, outcsv):
    with open(outcsv, 'w', newline='') as g:
        w = csv.writer(g)
        w.writerow(['item_id', 'timestamp', 'observed'])
        for fn in sorted(os.listdir(indir)):
            if not fn.endswith('.ods') or fn == 'wells.ods':
                continue
            m = monthly_means(parse_ods(os.path.join(indir, fn)))
            for k in sorted(m):
                w.writerow([fn[:-4], k, m[k]])
    print('written:', outcsv)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
