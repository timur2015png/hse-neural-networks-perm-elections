"""Reproducible preparation of the five Perm gubernatorial campaigns.

Public source values transcribed during research; no model training.
Run from the vault root. Original cross-region data are read, never changed.
"""
import json
import statistics
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'data'
WIKI = 'https://ru.wikipedia.org/w/index.php?oldid='
S96 = WIKI + '155348434'
S00 = 'https://perm.aif.ru/politic/skandaly_i_vtorye_tury_kak_golosovali_na_predydushchih_vyborah_glavy_prikamya?from_inject=1'
S00_CHECK = 'https://www.electoralgeography.com/ru/countries/r/russia/regions/59/2000-governor-election-perm.html'
S20 = WIKI + '156146363'
S25 = WIKI + '156146277'
rows = []

def add(year, day, name, dob, head, share, result_source, age_source, occupation, age_reported=None):
    election = date.fromisoformat(day)
    age = None
    if dob:
        birth = date.fromisoformat(dob)
        age = election.year - birth.year - ((election.month, election.day) < (birth.month, birth.day))
    elif age_reported is not None:
        age = age_reported
    rows.append(dict(year=year, date=day, name=name, dob=dob, age_observed=age,
                     regional_head=head, vote_share=share, occupation=occupation,
                     result_source=result_source, age_source=age_source,
                     role_source=result_source, split='O' if year <= 2017 else 'V' if year == 2020 else 'T'))

igum = 'https://pa.inion.ru/documents/15519/'
lev = 'https://www.permgaspi.ru/db/actors/index.php?char=%D0%9B'
parh = 'https://www.permgaspi.ru/politads/files/1423.pdf'
perh = 'https://www.permgaspi.ru/db/actors/index.php?id=680'
add(1996,'1996-12-08','Игумнов Геннадий Вячеславович','1936-10-27',1,42.38,S96,igum,'Губернатор Пермской области')
add(1996,'1996-12-08','Левитан Сергей Владимирович','1963-08-21',0,26.89,S96,lev,'Издатель газеты «Губернские вести»')
add(1996,'1996-12-08','Ильиных Владимир Владимирович',None,0,7.71,S96,None,'Генеральный директор АООТ «Уралинтергазстрой»')
add(1996,'1996-12-08','Перхун Юрий Николаевич','1941-07-01',0,4.89,S96,perh,'Заведующий отделом Пермского обкома КПРФ')
add(1996,'1996-12-08','Пархоменко Станислав Ильич','1945-01-25',0,4.22,S96,parh,'Начальник службы безопасности фирмы «Санта»')
add(1996,'1996-12-08','Новиков Александр Михайлович',None,0,3.11,S96,None,'Главный инженер института «Пермагропромпроект»')
add(2000,'2000-12-03','Трутнев Юрий Петрович','1956-03-01',0,51.48,S00,'https://www.kommersant.ru/doc/2269493','Мэр Перми')
add(2000,'2000-12-03','Игумнов Геннадий Вячеславович','1936-10-27',1,34.95,S00,igum,'Губернатор Пермской области')
add(2000,'2000-12-03','Анохин Павел Викторович','1962-11-15',0,5.62,S00,'https://ru.wikipedia.org/wiki/Анохин,_Павел_Викторович','Депутат Государственной Думы')
add(2000,'2000-12-03','Левитан Сергей Владимирович','1963-08-21',0,1.93,S00,lev,'Издатель газеты «Губернские вести»')
add(2000,'2000-12-03','Пархоменко Станислав Ильич','1945-01-25',0,.50,S00,parh,'Начальник службы экономической безопасности ЗАО «Камская кабельная компания»')
add(2000,'2000-12-03','Бурляков Юрий Васильевич','1949-01-12',0,.43,S00,'https://www.rcoit.ru/upload/iblock/ced/vest_16_2016.pdf','Заместитель председателя регионального отделения Партии пенсионеров')

regional = json.loads((ROOT/'raw'/'perm_2017.json').read_text(encoding='utf-8'))
for r in regional['rows']:
    if r['year'] == 2017 and 'пермск' in r['result_title'].lower():
        add(2017,r['date'],r['name'],r['dob'],r['regional_head'],r['vote_share'],r['result_source'],r['bio_source'],r['job'])
        rows[-1]['role_source'] = r['bio_source']

add(2020,'2020-09-13','Махонин Дмитрий Николаевич','1982-10-18',1,75.69,S20,S20,'Врио губернатора Пермского края')
add(2020,'2020-09-13','Айтакова Ксения Алексеевна','1982-03-01',0,13.63,S20,S20,'Помощник депутата Законодательного собрания Пермского края')
add(2020,'2020-09-13','Постников Олег Сергеевич','1965-08-02',0,5.66,S20,S20,'Депутат Законодательного собрания Пермского края')
add(2020,'2020-09-13','Козлов Евгений Михайлович','1954-06-12',0,2.35,S20,'https://www.rcoit.ru/upload/iblock/7af/vest_13%202016.pdf','Пенсионер, бывший директор ОАО «Пемос-Хенкель»')
add(2025,'2025-09-14','Махонин Дмитрий Николаевич','1982-10-18',1,70.94,S25,S20,'Губернатор Пермского края')
add(2025,'2025-09-14','Айтакова Ксения Алексеевна','1982-03-01',0,10.30,S25,S20,'Заместитель председателя Законодательного собрания Пермского края')
add(2025,'2025-09-14','Постников Олег Сергеевич','1965-08-02',0,7.89,S25,S20,'Депутат Законодательного собрания Пермского края')
add(2025,'2025-09-14','Шитов Денис Борисович','1987-01-26',0,5.87,S25,'https://base.garant.ru/401495985/','Депутат Законодательного собрания Пермского края')
# Source dated July 2025 states age 66 and birth year 1959: age on September
# election day remains 66. Do not invent a month/day for the date of birth.
add(2025,'2025-09-14','Караваева Людмила Анатольевна',None,0,3.26,S25,'https://www.business-class.su/news/2025/07/07/na-podbor-kto-pretenduet-na-uchastie-v-vyborah-gubernatora-permskogo-kraya','Пенсионер',age_reported=66)

assert len(rows)==26
assert len({(r['year'],r['name']) for r in rows})==26
median_age=statistics.median(r['age_observed'] for r in rows if r['split']=='O' and r['age_observed'] is not None)
history=Counter()
for r in sorted(rows,key=lambda r:(r['year'],r['name'])):
    name=r['name'].replace('ё','е')
    r['previous_perm_campaigns']=history[name]
    history[name]+=1
    r['age_imputed']=int(r['age_observed'] is None)
    r['age']=median_age if r['age_imputed'] else r['age_observed']
    assert 18<=r['age']<=100 and 0<=r['vote_share']<=100

features=['age','regional_head','previous_perm_campaigns']
shares=[r['vote_share'] for r in rows]
q1,_,q3=statistics.quantiles(shares,n=4,method='inclusive')
iqr=q3-q1
eda=dict(rows=len(rows),unique_people=len(history),campaigns=5,
         by_year=dict(sorted(Counter(r['year'] for r in rows).items())),
         by_split=dict(Counter(r['split'] for r in rows)),duplicates=0,
         age_missing_before=sum(r['age_imputed'] for r in rows),
         missing_model_values_after=sum(r[k] is None for r in rows for k in features+['vote_share']),
         train_age_median=median_age,age_min_observed=min(r['age_observed'] for r in rows if r['age_observed'] is not None),
         age_max_observed=max(r['age_observed'] for r in rows if r['age_observed'] is not None),
         share_min=min(shares),share_max=max(shares),share_median=statistics.median(shares),
         share_iqr_limits=[q1-1.5*iqr,q3+1.5*iqr],
         share_iqr_flags=[dict(year=r['year'],name=r['name'],share=r['vote_share']) for r in rows if r['vote_share']<q1-1.5*iqr or r['vote_share']>q3+1.5*iqr],
         share_sums_by_year={str(y):round(sum(r['vote_share'] for r in rows if r['year']==y),2) for y in sorted({r['year'] for r in rows})},
         imputed_rows=[dict(year=r['year'],name=r['name'],age=r['age']) for r in rows if r['age_imputed']])
metadata=dict(created='2026-11-23',features=features,target='vote_share',
              scope='First-round candidates, Perm region, 1996–2025; regional boundaries and political rules changed.',
              imputation='Unknown ages filled with median age of observed O rows only. Source age stays null.',
              previous_participations='Number of earlier first-round gubernatorial campaigns in this region since 1996; computed before current campaign, no future observations.',
              split='O: 1996,2000,2017; V:2020; T:2025. Whole campaigns stay together.',
              verification='Secondary result compilations and archival biographies. Not a full reconciliation against CEC protocols.',
              source_issues=['1996 rounded percentages differ by 0.01 between AIF and the count table; use the count-table values from the pinned Wikipedia revision.',
                             '2025 Wikipedia aggregate valid/invalid percentages are inconsistent with counts; they are not imported. Candidate percentages agree with reported candidate counts / 966406.',
                             'Exact date of birth unknown for Ilyinykh and Novikov; age imputation explicitly flagged.',
                             'Karavaeva: age 66 confirmed by July 2025 publication and birth year 1959; exact date of birth remains blank.'],
              result_crosscheck_2000=S00_CHECK)
(ROOT/'perm_data.json').write_text(json.dumps(dict(metadata=metadata,rows=rows),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(ROOT/'eda.json').write_text(json.dumps(eda,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(eda,ensure_ascii=False,indent=2))
