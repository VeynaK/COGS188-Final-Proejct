from pathlib import Path
import json
import numpy as np
from data import archive,seconds

def measure(data_dir,out):
    rows=[]
    for season in range(2016,2022):
        e=archive(data_dir,f'nbastats_{season}').drop_duplicates().sort_values(['GAME_ID','EVENTNUM'])
        e=e[e.EVENTMSGTYPE.isin([1,2,3,4,5])].copy();n=e.shift(-1)
        desc=e.HOMEDESCRIPTION.fillna('')+' '+e.VISITORDESCRIPTION.fillna('')
        lastmiss=(e.EVENTMSGTYPE==3)&desc.str.contains('MISS')&desc.str.contains(r'Free Throw (?:1 of 1|2 of 2|3 of 3)')&~desc.str.contains('Technical|Flagrant',case=False)
        late=(e.PERIOD>=4)&(seconds(e.PCTIMESTRING)<=300)
        valid=lastmiss&late&(n.EVENTMSGTYPE==4)&(e.GAME_ID==n.GAME_ID)&(e.PERIOD==n.PERIOD)
        team=e.PLAYER1_TEAM_ID.fillna(e.PLAYER1_ID.where(e.PLAYER1_ID>1000000000));nextteam=n.PLAYER1_TEAM_ID.fillna(n.PLAYER1_ID.where(n.PLAYER1_ID>1000000000));valid &= team.notna()&nextteam.notna()
        rows.append({'season':season,'missed_last_FTs_with_resolved_rebound':int(valid.sum()),'offensive_rebounds':int(((team==nextteam)&valid).sum())})
    n=sum(x['missed_last_FTs_with_resolved_rebound'] for x in rows);y=sum(x['offensive_rebounds'] for x in rows)
    result={'seasons':rows,'trials':n,'offensive_rebounds':y,'rate':y/n,'scope':'Last five minutes of fourth quarter and overtime, training seasons only; no close-score filter; technical/flagrant FTs excluded.'}
    (Path(out)/'ft_rebound_estimate.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True);p.add_argument('--output',required=True);a=p.parse_args();print(measure(a.data_dir,a.output))
