"""Public NBA data loading and possession cleaning."""
from pathlib import Path
import tarfile,urllib.request
import numpy as np
import pandas as pd

BASE = 'https://raw.githubusercontent.com/shufinskiy/nba_data/main/datasets/'

def archive(data_dir, name):
    path = Path(data_dir) / f'{name}.tar.xz'
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_suffix('.part')
        urllib.request.urlretrieve(BASE + path.name, temp)
        temp.replace(path)
    with tarfile.open(path) as tf:
        members = [m for m in tf.getmembers() if m.name.endswith('.csv') and m.isfile()]
        if len(members) != 1:
            raise ValueError('Expected one CSV in archive')
        return pd.read_csv(tf.extractfile(members[0]))

def seconds(series):
    parts = series.astype(str).str.split(':', expand=True).astype(float)
    return parts[0] * 60 + parts[1]

def clean_season(raw, season):
    # Each possession appears once per described event: omit event-specific columns.
    keys = [c for c in raw.columns if c not in ['DESCRIPTION', 'URL']]
    d = raw.drop_duplicates(keys).copy()
    n_unique = len(d)
    d['t'] = seconds(d.STARTTIME)
    d['elapsed'] = d.t - seconds(d.ENDTIME)
    d['margin'] = d.STARTSCOREDIFFERENTIAL.astype(int)
    d = d[(d.PERIOD >= 4) & (d.t <= 300) & (d.t > 0) & (d.margin.abs() <= 10)].copy()
    # Technical/flagrant free throws can belong to the other side; quarantine them.
    ambiguous = d.EVENTS.isna() | d.EVENTS.str.contains('Technical|T.FOUL|Flagrant|Clear Path|Transition Take', case=False, regex=True, na=False)
    d['EVENTS'] = d.EVENTS.fillna('')
    d['fta'] = d.EVENTS.str.count('Free Throw')
    d['ftm'] = d['fta'] - d.EVENTS.str.count(r'MISS [^\\\n]*Free Throw')
    d['points'] = (2*d.FG2M + 3*d.FG3M + d.ftm).astype(int)
    valid = (~ambiguous) & d.elapsed.between(0, 60) & d.points.between(0, 6)
    excluded = int((~valid).sum())
    d = d[valid].copy()
    d['action'] = 'normal'
    d.loc[(d.elapsed <= 8) & (d.FG2A > 0) & (d.FG3A == 0), 'action'] = 'quick2'
    d.loc[(d.elapsed <= 8) & (d.FG3A > 0) & (d.FG2A == 0), 'action'] = 'quick3'
    d.loc[(d.elapsed >= 18) & (d.FG2A + d.FG3A > 0), 'action'] = 'hold'
    d['foul_proxy'] = (d.NONSHOOTINGFOULSTHATRESULTEDINFTS > 0) & (d.elapsed <= 8) & (d.FG2A + d.FG3A == 0)
    d['turnover'] = (d.TURNOVERS > 0).astype(int)
    d['shooting_foul'] = (d.SHOOTINGFOULSDRAWN > 0).astype(int)
    d['season'] = season
    d['game'] = d.GAMEID.astype(str)
    audit = dict(season=season, raw_rows=len(raw), unique_possessions=n_unique, excluded_late_possessions=excluded, retained=len(d), games=d.game.nunique())
    return d, audit
