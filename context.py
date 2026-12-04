"""Event context and shot-detail joins. Raw data stays outside deliverables."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from data import archive,seconds

def build_context(data_dir,out):
    root=Path(data_dir);out=Path(out);poss=pd.read_csv(root/'research_possessions.csv');shots_all=[];poss_all=[];audits=[]
    for season in range(2016,2024):
        print('Joining event context',season,flush=True)
        raw_events=archive(root,f'nbastats_{season}')
        event_duplicates=int(raw_events.duplicated().sum())
        ev=raw_events.drop_duplicates().sort_values(['GAME_ID','EVENTNUM']).reset_index(drop=True)
        sh=archive(root,f'shotdetail_{season}').drop_duplicates()
        desc=ev.HOMEDESCRIPTION.fillna('')+' '+ev.VISITORDESCRIPTION.fillna('')
        ev['seconds']=seconds(ev.PCTIMESTRING);ev['elapsed_clock']=(ev.PERIOD-1)*720+(720-ev.seconds)
        home=ev[(ev.EVENTMSGTYPE==1)&ev.HOMEDESCRIPTION.notna()].groupby('GAME_ID').PLAYER1_TEAM_ABBREVIATION.agg(lambda x:x.mode().iloc[0])
        ev['home_abbr']=ev.GAME_ID.map(home)
        ev['actor_home']=(ev.PLAYER1_TEAM_ABBREVIATION==ev.home_abbr)
        ev.loc[ev.EVENTMSGTYPE==9,'actor_home']=ev.loc[ev.EVENTMSGTYPE==9,'HOMEDESCRIPTION'].notna()
        score=pd.to_numeric(ev.SCOREMARGIN.replace('TIE','0'),errors='coerce');ev['post_margin']=score.groupby(ev.GAME_ID).ffill().fillna(0)
        ev['pre_margin']=ev.groupby('GAME_ID').post_margin.shift().fillna(0)
        # Common/defensive personal fouls count toward the team penalty. Exclude
        # technical, offensive and double fouls based on source descriptions.
        counted=(ev.EVENTMSGTYPE==6)&~desc.str.contains(r'T\.FOUL|Technical|OFF\.|Offensive|Double',case=False,regex=True)
        for side,is_home in [('home',True),('away',False)]:
            ev['foul_'+side]=(counted&(ev.actor_home==is_home)).astype(int)
            ev['late_'+side]=((ev['foul_'+side]>0)&(ev.seconds<=120)).astype(int)
            groups=[ev.GAME_ID,ev.PERIOD]
            post=ev['foul_'+side].groupby(groups).cumsum();late=ev['late_'+side].groupby(groups).cumsum()
            pre=post-ev['foul_'+side];prelate=late-ev['late_'+side]
            limit=np.where(ev.PERIOD>4,3,4)
            ev['f_'+side]=((pre<limit)&((ev.seconds>120)|(prelate==0))).astype(int)
            ev['post_f_'+side]=((post<limit)&((ev.seconds>120)|(late==0))).astype(int)
            charged=(ev.EVENTMSGTYPE==9)&(ev.HOMEDESCRIPTION.notna()|ev.VISITORDESCRIPTION.notna())&(ev.actor_home==is_home)
            ev['timeout_'+side]=charged.astype(int)
            total=ev['timeout_'+side].groupby(ev.GAME_ID).cumsum();quarter=ev['timeout_'+side].groupby(groups).cumsum()
            # Track charged events from game start. Late caps differ before 2017.
            rem=np.maximum(0,7-total)
            if season>=2017:
                rem=np.where(ev.PERIOD==4,np.minimum(rem,4-quarter),rem)
                late_charged=(charged&(ev.PERIOD==4)&(ev.seconds<=180)).astype(int).groupby(ev.GAME_ID).cumsum()
                rem=np.where((ev.PERIOD==4)&(ev.seconds<=180),np.maximum(0,np.minimum(rem+late_charged,2)-late_charged),rem)
            rem=np.where(ev.PERIOD>4,np.maximum(0,2-quarter),rem)
            ev['post_k_'+side]=np.clip(rem,0,2).astype(int)
            ev['k_'+side]=np.clip(rem+charged.astype(int),0,2).astype(int)
            ev['timeout_cum_'+side]=total
        # Exact game/event join: inspect row cardinality and missing keys.
        cols=['GAME_ID','EVENTNUM','pre_margin','home_abbr','actor_home','f_home','f_away','k_home','k_away']
        shot_events=ev[ev.EVENTMSGTYPE.isin([1,2])][cols]
        shot=sh.merge(shot_events,left_on=['GAME_ID','GAME_EVENT_ID'],right_on=['GAME_ID','EVENTNUM'],how='left',validate='one_to_one',indicator=True)
        matched=shot['_merge']=='both';audit={'season':season,'shots':len(shot),'matched':int(matched.sum()),'unmatched':int((~matched).sum()),'exact_event_duplicates_removed':event_duplicates}
        shot=shot[matched].copy();shot['t']=shot.MINUTES_REMAINING*60+shot.SECONDS_REMAINING
        shot['margin']=np.where(shot.actor_home,shot.pre_margin,-shot.pre_margin);shot['home']=shot.actor_home.astype(int);shot['season']=season;shot['game']=shot.GAME_ID.astype(str)
        shot=shot[(shot.PERIOD>=4)&(shot.t<=300)&(shot.margin.abs()<=10)]
        shots_all.append(shot[['season','game','t','margin','home','SHOT_TYPE','SHOT_ZONE_BASIC','SHOT_DISTANCE','SHOT_MADE_FLAG','LOC_X','LOC_Y']])
        # Attach nearest earlier clock context; same-clock ordering is ambiguous
        # across source possession boundaries, so count these as approximate.
        p=poss[poss.season==season].copy();rows=[]
        lookup={str(g):group for g,group in ev.groupby('GAME_ID',sort=False)}
        for game,g in p.groupby('game',sort=False):
            events=lookup.get(str(game))
            if events is None:continue
            h=events.home_abbr.iloc[0]
            for period,pg in g.groupby('PERIOD'):
                e=events[events.PERIOD==period].sort_values(['seconds','EVENTNUM'],ascending=[False,True])
                if e.empty:continue
                clocks=-e.seconds.to_numpy();starts=np.searchsorted(clocks,-pg.t.to_numpy(),side='left')-1
                # Use all preceding game context if first event in the period.
                prev=e.iloc[np.maximum(starts,0)]
                own_home=(pg.OPPONENT!=h).to_numpy()
                frame=pg.copy();frame['home']=own_home.astype(int)
                for tag in ['f','k']:
                    hv=prev['post_'+tag+'_home'].to_numpy();av=prev['post_'+tag+'_away'].to_numpy()
                    frame['own_'+tag]=np.where(own_home,hv,av);frame['opp_'+tag]=np.where(own_home,av,hv)
                # Late foul-to-give rule must also be enforced at the query time.
                for side in ['own','opp']:
                    frame[side+'_f']=frame[side+'_f'].astype(int)
                endseconds=seconds(pg.ENDTIME).to_numpy();endidx=np.searchsorted(clocks,-endseconds,side='right')-1;last=e.iloc[np.maximum(endidx,0)]
                hc=last.timeout_cum_home.to_numpy()-prev.timeout_cum_home.to_numpy();ac=last.timeout_cum_away.to_numpy()-prev.timeout_cum_away.to_numpy()
                frame['own_timeout_used']=(np.where(own_home,hc,ac)>0).astype(int);frame['opp_timeout_used']=(np.where(own_home,ac,hc)>0).astype(int)
                rows.append(frame)
        poss_all.extend(rows);audit['late_shots']=len(shot);audits.append(audit)
    p=pd.concat(poss_all,ignore_index=True);s=pd.concat(shots_all,ignore_index=True)
    p.to_csv(root/'possessions_with_context.csv',index=False);s.to_csv(root/'shots_with_context.csv',index=False);pd.DataFrame(audits).to_csv(out/'shot_join_audit.csv',index=False)
    (out/'context_notes.json').write_text(json.dumps({'method':'exact shot join on game/event; possession context from nearest prior game-clock event','known_approximations':['Same-clock cross-source possession boundaries can be ambiguous','2016-17 timeout rules are represented only by the saturated 0/1/2+ count','Timeout charging uses home/away descriptions; ambiguous descriptions and mandatory timeout timing remain approximate','Foul counting uses event description exclusions and requires manual review']},indent=2))
    return p,s

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True);p.add_argument('--output',required=True);a=p.parse_args();build_context(a.data_dir,a.output)
