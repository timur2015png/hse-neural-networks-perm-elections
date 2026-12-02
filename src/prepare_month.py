"""Add the calendar month to the retained election dataset without changing old fields."""
from pathlib import Path
from datetime import date
from collections import Counter
import argparse
import csv
import hashlib
import json

CAMPAIGNS = {
    1996: ('1996-12-08', 'https://www.permgaspi.ru/images/ikpk30/4.html'),
    2000: ('2000-12-03', 'https://www.permgaspi.ru/politads/doc/912'),
    2017: ('2017-09-10', 'https://www.interfax-russia.ru/volga/main/vybory-glavy-prikamya-proydut-10-sentyabrya'),
    2020: ('2020-09-13', 'https://base.garant.ru/74653974/'),
    2025: ('2025-09-14', 'https://base.garant.ru/412180282/'),
}
OLD_FEATURES = ['age', 'regional_head', 'previous_perm_campaigns']
FEATURES = OLD_FEATURES + ['election_month']

def write_csv(path, headers, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

def main(source, output):
    source = Path(source)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw = source.read_bytes()
    original = json.loads(raw.decode('utf-8-sig'))
    updated = json.loads(json.dumps(original))
    assert updated['metadata']['features'] == OLD_FEATURES
    rows = updated['rows']
    assert len(rows) == 26
    # Из даты выборов извлекаем месяц; остальные значения строки сохраняем.
    for row in rows:
        expected, _ = CAMPAIGNS[row['year']]
        assert row['date'] == expected
        row['election_month'] = date.fromisoformat(row['date']).month
    for old, new in zip(original['rows'], rows):
        assert {k: v for k, v in new.items() if k != 'election_month'} == old
    metadata = updated['metadata']
    metadata['features'] = FEATURES
    metadata['month_added'] = '2026-12-01'
    metadata['source_sha256_before_month'] = hashlib.sha256(raw).hexdigest()
    metadata['election_month_definition'] = 'Calendar month (1–12), extracted from the retained first-round election date; for multi-day voting use the official final election day.'
    metadata['model_columns'] = {'X1': 'age', 'X2': 'regional_head', 'X3': 'previous_perm_campaigns', 'X4': 'election_month', 'D1': 'vote_share'}
    metadata['month_limitation'] = 'Only September (9) and December (12) occur. December belongs to 1996/2000 and September to 2017/2020/2025, so month is confounded with historical period and election conditions. These data do not isolate a causal seasonal effect.'
    metadata['campaign_dates'] = [{'year': y, 'date': d, 'month': date.fromisoformat(d).month, 'source': url} for y, (d, url) in CAMPAIGNS.items()]
    metadata['model_status'] = 'Dataset only. Existing three-input weights, forecasts and errors are not results of a retrained four-input model.'
    (output / 'perm_data_month.json').write_text(json.dumps(updated, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    headers = ['X1', 'X2', 'X3', 'X4', 'D1']
    # Сохраняем исходное разбиение на обучение O, валидацию V и проверку T.
    for split, expected in [('O', 17), ('V', 4), ('T', 5)]:
        subset = [r for r in rows if r['split'] == split]
        assert len(subset) == expected
        write_csv(output / f'{split}_4_inputs.csv', headers, [[r[k] for k in FEATURES] + [r['vote_share']] for r in subset])
    write_csv(output / 'all_candidates_month.csv', ['year', 'date', 'name', 'split'] + headers,
              [[r['year'], r['date'], r['name'], r['split']] + [r[k] for k in FEATURES] + [r['vote_share']] for r in rows])
    write_csv(output / 'campaign_dates.csv', ['year', 'date', 'month', 'source'],
              [[y, d, date.fromisoformat(d).month, url] for y, (d, url) in CAMPAIGNS.items()])
    summary = {'rows': len(rows), 'splits': dict(Counter(r['split'] for r in rows)),
               'month_counts': dict(Counter(r['election_month'] for r in rows)),
               'original_row_fields_preserved': True, 'source_sha256': hashlib.sha256(raw).hexdigest()}
    (output / 'validation.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', help='Original three-input perm_data.json')
    parser.add_argument('output', help='Destination directory for the four-input dataset')
    args = parser.parse_args()
    main(args.source, args.output)
