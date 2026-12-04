"""NBA Shotcall: outcome-unconditioned action model and reproducible experiments.

Actions set shot mix and timing. Turnover/foul/accuracy models never take the
retrospectively labeled action as an input. This is a structural assumption,
not identification of causal effects from observational play-by-play.
"""
from pathlib import Path
from math import comb
import json,time,hashlib
import numpy as np
import pandas as pd
import joblib
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression,PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss,brier_score_loss,mean_absolute_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import archive,clean_season

ACTIONS=['quick2','quick3','normal','hold','defend','foul']
SEEDS=[17,42,188]

def load_data(data_dir,out):
    data_dir=Path(data_dir);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    parts=[];audit=[];manifest=[]
    for season in range(2016,2024):
        raw=archive(data_dir,f'pbpstats_{season}');d,a=clean_season(raw,season)
        parts.append(d);audit.append(a)
        path=data_dir/f'pbpstats_{season}.tar.xz'
        manifest.append({'file':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    d=pd.concat(parts,ignore_index=True)
    d=d.sort_values(['game','PERIOD','t'],ascending=[True,True,False]).reset_index(drop=True)
    n=d.shift(-1)
    end=d.ENDTIME.str.split(':',expand=True).astype(float);end=end[0]*60+end[1]
    adjacent=(d.game==n.game)&(d.PERIOD==n.PERIOD)&(d.OPPONENT!=n.OPPONENT)&(end==n.t)&(d.t>n.t)
    bad=adjacent & ((n.margin+d.margin+d.points)!=0)
    # Exclude both sides of an inconsistent score transition, before any fitting.
    exclude=bad|bad.shift(1,fill_value=False)
    d.loc[exclude,['season','game','STARTTIME','ENDTIME','margin','points','EVENTS']].to_csv(data_dir/'score_exceptions_to_review.csv',index=False)
    status={'retained_before_reconciliation':len(d),'adjacent_pairs':int(adjacent.sum()),'inconsistent_pairs':int(bad.sum()),'excluded_rows':int(exclude.sum())}
    d=d[~exclude].reset_index(drop=True)
    d['fga']=d.FG2A+d.FG3A;d['fgm']=d.FG2M+d.FG3M
    # FT-only non-shooting possessions are excluded from normal play model fitting.
    d['normal_play']=~((d.NONSHOOTINGFOULSTHATRESULTEDINFTS>0)&(d.fga==0))
    pd.DataFrame(audit).to_csv(out/'data_audit.csv',index=False)
    d.groupby('action').agg(possessions=('game','size'),turnover_rate=('turnover','mean'),mean_points=('points','mean')).to_csv(out/'label_audit.csv')
    (out/'data_integrity.json').write_text(json.dumps(status,indent=2))
    (out/'data_manifest.json').write_text(json.dumps(manifest,indent=2))
    d.drop(columns=['EVENTS','DESCRIPTION','URL'],errors='ignore').to_csv(data_dir/'research_possessions.csv',index=False)
    d.sample(50,random_state=188)[['season','game','STARTTIME','ENDTIME','action','points','EVENTS']].to_csv(data_dir/'research_review_sample.csv',index=False)
    return d

def features(d,interaction=False):
    # Clip to observed feature support, rather than extrapolate beyond margin ±10.
    t=np.clip(np.asarray(d['t'],float),0,300)/120
    m=np.clip(np.asarray(d['margin'],float),-10,10)/10
    return np.column_stack([t,m,t*m]) if interaction else np.column_stack([t,m])

def binomial_rows(d,kind):
    if kind=='turnover':
        x=d[d.normal_play].copy()
        opportunities=x.fga+x.TURNOVERS+((x.shooting_foul>0)&(x.fgm==0)).astype(int)
        x=x[opportunities>0];trials=opportunities[opportunities>0].to_numpy();success=x.TURNOVERS.to_numpy()
    elif kind=='foul':
        x=d[d.normal_play].copy();successes=((x.shooting_foul>0)&(x.fgm==0)).astype(int)
        opportunities=x.fga+successes
        x=x[opportunities>0];trials=opportunities[opportunities>0].to_numpy();success=successes[opportunities>0].to_numpy()
    elif kind in ['shot2','shot3']:
        k='FG2' if kind=='shot2' else 'FG3';x=d[d[k+'A']>0];trials=x[k+'A'].to_numpy();success=x[k+'M'].to_numpy()
    elif kind=='three_mix':
        x=d[d.fga>0];trials=x.fga.to_numpy();success=x.FG3A.to_numpy()
    elif kind=='rebound':
        # Avoid counting FT rebounds against field-goal misses.
        x=d[(d.fta==0)&(d.fga>d.fgm)].copy();trials=(x.fga-x.fgm).to_numpy();success=x.OFFENSIVEREBOUNDS.to_numpy()
        keep=(success>=0)&(success<=trials);x=x[keep];trials=trials[keep];success=success[keep]
    elif kind=='free_throw':
        x=d[d.fta>0];trials=x.fta.to_numpy();success=x.ftm.to_numpy()
    elif kind=='and_one':
        x=d[d.fgm>0];trials=np.ones(len(x));success=((x.fta==1)&(x.shooting_foul>0)).astype(int).to_numpy()
    else:raise ValueError(kind)
    return x,trials.astype(float),success.astype(float)

def fit_weighted(frame,trials,success,C,interaction):
    X=features(frame,interaction)
    xx=np.concatenate([X,X]);yy=np.r_[np.ones(len(X)),np.zeros(len(X))];w=np.r_[success,trials-success]
    keep=w>0
    m=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=500))
    m.fit(xx[keep],yy[keep],logisticregression__sample_weight=w[keep])
    return m

def binomial_scores(p,n,y):
    p=np.clip(p,1e-9,1-1e-9)
    return float(-(y*np.log(p)+(n-y)*np.log1p(-p)).sum()/n.sum()),float((y*(1-p)**2+(n-y)*p**2).sum()/n.sum())

def predict(model,frame):
    return model['fit'].predict_proba(features(frame,model['interaction']))[:,1]

def fit_all(data,out):
    out=Path(out);train=data[data.season<=2021];test=data[data.season>=2022]
    models={};metrics=[];cal=[];cvrows=[]
    for kind in ['turnover','foul','shot2','shot3','rebound','free_throw','three_mix','and_one']:
        print('Fitting',kind,flush=True)
        d,n,y=binomial_rows(train,kind);te,nn,yy=binomial_rows(test,kind)
        folds=list(GroupKFold(5).split(d,groups=d.game))
        trials=[]
        for interaction in [False,True]:
            for C in [.1,1,10]:
                scores=[]
                for tr,va in folds:
                    m=fit_weighted(d.iloc[tr],n[tr],y[tr],C,interaction)
                    pr=m.predict_proba(features(d.iloc[va],interaction))[:,1]
                    scores.append(binomial_scores(pr,n[va],y[va])[0])
                cv=float(np.mean(scores));trials.append((cv,C,interaction));cvrows.append(dict(model=kind,C=C,interaction=interaction,cv_log_loss=cv))
        cv,C,interaction=min(trials)
        m=fit_weighted(d,n,y,C,interaction);models[kind]={'fit':m,'interaction':interaction}
        pr=predict(models[kind],te);loss,brier=binomial_scores(pr,nn,yy);rate=y.sum()/n.sum();base_loss,base_brier=binomial_scores(np.full(len(te),rate),nn,yy)
        metrics.append(dict(model=kind,train_trials=int(n.sum()),test_trials=int(nn.sum()),C=C,interaction=interaction,cv_log_loss=cv,test_log_loss=loss,baseline_log_loss=base_loss,brier=brier,baseline_brier=base_brier,training_rate=rate))
        for b in range(10):
            mask=np.minimum((pr*10).astype(int),9)==b
            if mask.any():cal.append(dict(model=kind,bin=b,predicted=np.average(pr[mask],weights=nn[mask]),observed=yy[mask].sum()/nn[mask].sum(),trials=int(nn[mask].sum())))
    # Single-chance durations avoid treating repeat attempts as one shot duration.
    single=train[train.normal_play & (train.OFFENSIVEREBOUNDS==0) & (train.elapsed>0)&(train.elapsed<=24)]
    target=single.elapsed
    dur=make_pipeline(StandardScaler(),PoissonRegressor(alpha=.1,max_iter=500)).fit(features(single),target)
    test_single=test[test.normal_play&(test.OFFENSIVEREBOUNDS==0)&(test.elapsed>0)&(test.elapsed<=24)]
    models['duration']={'fit':dur,'interaction':False}
    # Timing parameters and action frequencies include failures, not just made shots.
    early=single[single.elapsed<=8]
    models['quick_seconds']=float(early.elapsed.mean())
    # Missed FT offensive rebounds: proxy only; preserve uncertainty in experiments.
    models['ft_rebound']=.15
    models['notes']={'ft_rebound':'Assumed 0.15; evaluated at 0.05 and 0.25 in sensitivity. Not estimated from reliable last-FT labels.'}
    models['duration_mae']=float(mean_absolute_error(test_single.elapsed,dur.predict(features(test_single))))
    joblib.dump(models,out/'transition_models.joblib');pd.DataFrame(metrics).to_csv(out/'model_metrics.csv',index=False);pd.DataFrame(cal).to_csv(out/'model_calibration.csv',index=False);pd.DataFrame(cvrows).to_csv(out/'cross_validation.csv',index=False)
    (out/'duration_metrics.json').write_text(json.dumps({'test_MAE_seconds':models['duration_mae'],'quick_mean_seconds':models['quick_seconds'],'test_n':len(test_single)},indent=2))
    return models

class Environment:
    """Finite chance-level MDP. state=(time bin,margin,ball,clock class).

    clock class is fresh=24 or rebound=14. Both teams in bonus, no timeout
    decisions. Action choice cannot condition on a realized make/miss/turnover.
    Every chance consumes >=1 time bin; FT draws happen inside that chance.
    """
    def __init__(self,models,train,dt=4,bound=30,quick_turnover_multiplier=1.,ft_rebound=None,accuracy_delta=0.):
        self.models=models;self.train=train;self.dt=dt;self.bound=bound;self.nt=120//dt;self.nd=bound*2+1
        self.shape=(self.nt+1,self.nd,2,2);self.n=int(np.prod(self.shape));self.legal={};self.kernel={};self.mix={};self.behavior={};self.ft_rebound=models['ft_rebound'] if ft_rebound is None else ft_rebound
        self.quick_turnover_multiplier=quick_turnover_multiplier;self.accuracy_delta=accuracy_delta
        self._build();self.rng=np.random.default_rng(188)
    def idx(self,t,d,p,c=0):return int(np.ravel_multi_index((int(t),int(np.clip(d,-self.bound,self.bound))+self.bound,int(p),int(c)),self.shape))
    def decode(self,s):
        t,d,p,c=np.unravel_index(s,self.shape);return int(t),int(d-self.bound),int(p),int(c)
    def terminal(self,d):return 1. if d>0 else .5 if d==0 else 0.
    def _ft_outcomes(self,n,ft):
        # Track final FT separately: only its miss creates a rebound opportunity.
        events=[]
        for earlier in range(n):
            q=comb(n-1,earlier)*ft**earlier*(1-ft)**(n-1-earlier)
            events.extend([(earlier+1,False,q*ft),(earlier,False,q*(1-ft)*(1-self.ft_rebound)),(earlier,True,q*(1-ft)*self.ft_rebound)])
        return events
    def outcomes(self,a,r):
        ft=r['free_throw']
        if a==5:return self._ft_outcomes(2,ft)
        tau=np.clip(r['turnover']*(self.quick_turnover_multiplier if a in [0,1] else 1),.001,.6)
        foul=r['foul'];mix=0 if a==0 else 1 if a==1 else r['three_mix'];events=[(0,False,tau)]
        for points,weight in [(2,1-mix),(3,mix)]:
            if weight==0:continue
            for k,keep,q in self._ft_outcomes(points,ft):events.append((k,keep,(1-tau)*foul*weight*q))
            make=np.clip(r['shot2' if points==2 else 'shot3']+self.accuracy_delta,.01,.99)
            mass=(1-tau)*(1-foul)*weight
            events.extend([(points,False,mass*make),(0,True,mass*(1-make)*r['rebound']),(0,False,mass*(1-make)*(1-r['rebound']))])
        return events
    def durations(self,t,c,a,mean):
        # Round legal shot-clock capacity down to the grid. Never score after time expires.
        cap=max(1,min(t,(24 if c==0 else 14)//self.dt))
        if a==5:return np.array([1]),np.array([1.])
        if a==3:return np.array([cap]),np.array([1.])
        maxbin=min(cap,max(1,8//self.dt)) if a in [0,1] else cap
        mu=self.models['quick_seconds'] if a in [0,1] else mean
        values=np.arange(1,maxbin+1)
        # Poisson mass over continuous-second grid buckets, conditioned on deadline.
        upper=values*self.dt;lower=(values-1)*self.dt
        probs=poisson.cdf(upper,mu)-poisson.cdf(lower,mu)
        probs[0]+=poisson.pmf(0,mu)
        if probs.sum()<1e-12:probs=np.ones(len(values))
        return values,probs/probs.sum()
    def _build(self):
        grid=pd.DataFrame([(t*self.dt,d) for t in range(1,self.nt+1) for d in range(-self.bound,self.bound+1)],columns=['t','margin'])
        predictions={k:predict(v,grid).reshape(self.nt,self.nd) for k,v in self.models.items() if k in ['turnover','foul','shot2','shot3','rebound','free_throw','three_mix']}
        dur=self.models['duration']['fit'].predict(features(grid)).reshape(self.nt,self.nd)
        # Behavior is a proxy policy, not recovered intention. Smooth sparse cells.
        tr=self.train[self.train.normal_play].copy();tr['tb']=(tr.t//30).astype(int);tr['db']=(tr.margin//3).astype(int)
        counts=tr.groupby(['tb','db','action']).size()
        for t in range(1,self.nt+1):
            for d in range(-self.bound,self.bound+1):
                for p in [0,1]:
                    margin=d if p else -d;r={k:float(arr[t-1,margin+self.bound]) for k,arr in predictions.items()}
                    for c in [0,1]:
                        s=self.idx(t,d,p,c);self.legal[s]=[0,1,2,3] if p else [4,5]
                        w=np.array([counts.get((t*self.dt//30,margin//3,ACTIONS[a]),0)+1 for a in range(4)],float);w/=w.sum();self.mix[s]=w
                        self.behavior[s]=int(np.argmax(w)) if p else 4
                        for a in self.legal[s]:
                            choices=[(a,1.)] if a!=4 else list(enumerate(w));agg={}
                            for choice,weight in choices:
                                times,probs=self.durations(t,c,choice,dur[t-1,margin+self.bound])
                                for points,keep,q in self.outcomes(choice,r):
                                    for elapsed,pr in zip(times,probs):
                                        sp=self.idx(t-elapsed,d+(points if p else -points),p if keep else 1-p,1 if keep else 0)
                                        agg[sp]=agg.get(sp,0)+weight*q*pr
                            ids=np.array(list(agg),int);prob=np.array(list(agg.values()));prob/=prob.sum();self.kernel[s,a]=(ids,prob)
    def reset(self,seed=None,state=None):
        if seed is not None:self.rng=np.random.default_rng(seed)
        self.state=self.idx(self.rng.integers(1,self.nt+1),self.rng.integers(-10,11),self.rng.integers(2),self.rng.integers(2)) if state is None else int(state)
        return self.state
    def step(self,a):
        if a not in self.legal.get(self.state,[]):raise ValueError('Illegal action or terminal state')
        ids,pr=self.kernel[self.state,a];self.state=int(self.rng.choice(ids,p=pr));t,d,p,c=self.decode(self.state)
        return self.state,self.terminal(d) if t==0 else 0.,t==0,{}

def solve(env,policy=None,stochastic=False):
    v=np.zeros(env.n);q=np.full((env.n,6),-np.inf);pi=np.full(env.n,-1,int)
    for d in range(-env.bound,env.bound+1):
        for p in [0,1]:
            for c in [0,1]:v[env.idx(0,d,p,c)]=env.terminal(d)
    for s,actions in env.legal.items():
        for a in actions:
            ids,pr=env.kernel[s,a];q[s,a]=pr@v[ids]
        pi[s]=actions[np.argmax(q[s,actions])] if policy is None else policy[s]
        v[s]=env.mix[s]@q[s,:4] if stochastic and env.decode(s)[2] else q[s,4] if stochastic else q[s,pi[s]]
    return v,pi,q

def value_iteration(env,tol=1e-10):
    # Synchronous finite-horizon Bellman iteration independently checks backward DP.
    v=np.zeros(env.n)
    for d in range(-env.bound,env.bound+1):
        for p in [0,1]:
            for c in [0,1]:v[env.idx(0,d,p,c)]=env.terminal(d)
    for it in range(env.nt+1):
        new=v.copy()
        for s,actions in env.legal.items():new[s]=max(env.kernel[s,a][1]@v[env.kernel[s,a][0]] for a in actions)
        residual=float(np.max(abs(new-v)));v=new
        if residual<tol:return v,it+1,residual
    return v,it+1,residual

def starts(env,data,n=10000):
    # Prespecified held-out regulation states, both team perspectives balanced.
    d=data[(data.PERIOD==4)&(data.t<=120)].reset_index(drop=True);rng=np.random.default_rng(991)
    rows=d.iloc[rng.integers(len(d),size=n)];sides=rng.integers(2,size=n)
    return np.array([env.idx(max(1,min(env.nt,int(np.ceil(row.t/env.dt)))),int(row.margin)*(1 if p else -1),p,0) for (_,row),p in zip(rows.iterrows(),sides)])

def learn(env,kind,episodes,seed,eval_starts,dp_v):
    rng=np.random.default_rng(seed);q=np.zeros((env.n,6));counts=np.zeros_like(q);history=[];begin=time.perf_counter()
    checkpoints=sorted(set([min(1000,episodes),min(10000,episodes),min(50000,episodes),episodes]))
    for ep in range(1,episodes+1):
        s=env.reset(seed=int(rng.integers(2**31)));trajectory=[];epsilon=max(.05,1-ep/(episodes*.8))
        while True:
            actions=env.legal[s];a=int(rng.choice(actions)) if rng.random()<epsilon else actions[np.argmax(q[s,actions])]
            sp,r,done,_=env.step(a);trajectory.append((s,a))
            if kind=='Q-learning':
                counts[s,a]+=1;alpha=counts[s,a]**(-.6)
                target=r if done else max(q[sp,b] for b in env.legal[sp]);q[s,a]+=alpha*(target-q[s,a])
            s=sp
            if done:break
        if kind=='Monte Carlo':
            for s,a in trajectory:counts[s,a]+=1;q[s,a]+=(r-q[s,a])/counts[s,a]
        if ep in checkpoints:
            pi=np.full(env.n,-1,int)
            for s,actions in env.legal.items():pi[s]=actions[np.argmax(q[s,actions])]
            v,_,_=solve(env,pi);est=np.array([max(q[s,a] for a in env.legal[s]) for s in eval_starts])
            history.append(dict(method=kind,seed=seed,episodes=ep,seconds=time.perf_counter()-begin,value=float(v[eval_starts].mean()),gap=float((dp_v[eval_starts]-v[eval_starts]).mean()),learned_value_MAE=float(np.mean(abs(est-dp_v[eval_starts])))))
    return pi,v,q,history

def monte_carlo(env,policy,initial,seed=551):
    rng=np.random.default_rng(seed);returns=[];visits=np.zeros(env.n)
    for s in initial:
        env.reset(seed=int(rng.integers(2**31)),state=int(s))
        while True:
            visits[env.state]+=1;_,r,done,_=env.step(int(policy[env.state]))
            if done:returns.append(r);break
    x=np.array(returns);se=float(x.std(ddof=1)/np.sqrt(len(x)))
    return dict(simulated_value=float(x.mean()),ci_low=float(max(0,x.mean()-1.96*se)),ci_high=float(min(1,x.mean()+1.96*se))),visits,x

def validate_game_outcomes(data_dir,data,env,out,value_solver=None,state_constructor=None):
    records=[]
    for year in [2022,2023]:
        raw=archive(data_dir,f'nbastats_{year}')
        for game,g in raw.groupby('GAME_ID',sort=False):
            home=g[(g.EVENTMSGTYPE==1)&g.HOMEDESCRIPTION.notna()].PLAYER1_TEAM_ABBREVIATION.dropna();away=g[(g.EVENTMSGTYPE==1)&g.VISITORDESCRIPTION.notna()].PLAYER1_TEAM_ABBREVIATION.dropna();scores=g.SCOREMARGIN.dropna()
            if len(home) and len(away) and len(scores):records.append(dict(game=str(game),home_team=home.mode().iloc[0],away_team=away.mode().iloc[0],home_won=int(int(scores.iloc[-1])>0)))
    d=data[(data.season>=2022)&(data.PERIOD==4)&(data.t<=120)].copy();d['game']=d.game.astype(str)
    d=d.merge(pd.DataFrame(records),on='game',validate='many_to_one').sort_values(['game','t'],ascending=[True,False]).drop_duplicates('game')
    assert ((d.OPPONENT==d.home_team)|(d.OPPONENT==d.away_team)).all()
    y=np.where(d.OPPONENT==d.home_team,1-d.home_won,d.home_won)
    v,_,_=(value_solver or solve)(env,stochastic=True)
    pr=np.array([v[state_constructor(row) if state_constructor else env.idx(int(np.ceil(row.t/env.dt)),row.margin,1)] for _,row in d.iterrows()])
    losses=(pr-y)**2;rng=np.random.default_rng(731);boot=np.array([losses[rng.integers(len(losses),size=len(losses))].mean() for _ in range(1000)])
    table=pd.DataFrame(dict(prediction=pr,outcome=y));table['bin']=np.minimum((pr*10).astype(int),9);table.groupby('bin').agg(predicted=('prediction','mean'),observed=('outcome','mean'),games=('outcome','size')).to_csv(Path(out)/'game_calibration.csv')
    metrics=dict(games=len(d),brier=float(losses.mean()),brier_CI_low=float(np.quantile(boot,.025)),brier_CI_high=float(np.quantile(boot,.975)),constant_half_brier=.25)
    (Path(out)/'game_validation.json').write_text(json.dumps(metrics,indent=2));return metrics

def checks(env,v,pi):
    for (s,a),(ids,pr) in env.kernel.items():
        assert np.all(pr>=0) and np.isclose(pr.sum(),1)
        assert all(env.decode(i)[0]<env.decode(s)[0] for i in ids)
        assert a in env.legal[s]
    assert np.all((v>=0)&(v<=1+1e-9));assert np.allclose(solve(env,pi)[0],v)
    vi,it,res=value_iteration(env);assert np.allclose(vi,v,atol=1e-9)
    return dict(states=env.n,transitions=len(env.kernel),value_iteration_sweeps=it,maximum_DP_VI_difference=float(np.max(abs(vi-v))),residual=res)

def figures(out):
    out=Path(out);cal=pd.read_csv(out/'model_calibration.csv');fig,axs=plt.subplots(2,3,figsize=(10,6),layout='constrained')
    for ax,kind in zip(axs.flat,['turnover','foul','shot2','shot3','rebound','free_throw']):
        c=cal[cal.model==kind];ax.plot([0,1],[0,1],'--',color='gray');ax.plot(c.predicted,c.observed,'o-');ax.set(title=kind,xlim=(0,1),ylim=(0,1),xlabel='Predicted',ylabel='Observed')
    fig.savefig(out/'calibration.png',dpi=180);plt.close(fig)
    curves=pd.read_csv(out/'learning_curves.csv');fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    for method,g in curves.groupby('method'):
        z=g.groupby('episodes').gap.agg(['mean','min','max']);ax.plot(z.index,100*z['mean'],'o-',label=method);ax.fill_between(z.index,100*z['min'],100*z['max'],alpha=.15)
    ax.axhline(1,color='gray',ls='--',label='1 percentage point');ax.set(xlabel='Training episodes',ylabel='Gap to DP in percentage points',title='Learning progress across three seeds');ax.legend();fig.savefig(out/'learning.png',dpi=180);plt.close(fig)
    pol=pd.read_csv(out/'dp_policy.csv');fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for p,ax in zip([1,0],axs):
        z=pol[(pol.our_ball==p)&(pol.clock_class==0)&(pol.margin.abs()<=10)].pivot(index='margin',columns='seconds',values='action_id');im=ax.imshow(z,origin='lower',aspect='auto',extent=[4,120,-10.5,10.5],vmin=-.5,vmax=5.5,cmap=plt.get_cmap('tab10',6));ax.set(title='Our ball' if p else 'Opponent ball',xlabel='Seconds remaining',ylabel='Our score margin')
    fig.colorbar(im,ax=axs,ticks=range(6),fraction=.03).ax.set_yticklabels(ACTIONS);fig.savefig(out/'policy_map.png',dpi=180);plt.close(fig)

def run(data_dir,out,episodes=100000):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);print('Cleaning data',flush=True);data=load_data(data_dir,out);models=fit_all(data,out);train=data[data.season<=2021];test=data[data.season>=2022]
    print('Constructing main MDP',flush=True);env=Environment(models,train);v,dp,qdp=solve(env);check=checks(env,v,dp);initial=starts(env,test)
    policy_rows=[dict(seconds=env.decode(s)[0]*env.dt,margin=env.decode(s)[1],our_ball=env.decode(s)[2],clock_class=env.decode(s)[3],action_id=int(dp[s]),action=ACTIONS[dp[s]],win_value=v[s]) for s in env.legal];pd.DataFrame(policy_rows).to_csv(out/'dp_policy.csv',index=False)
    policies={'DP':dp};values={'DP':v};hist=[];learner_rows=[]
    for method in ['Monte Carlo','Q-learning']:
        for seed in SEEDS:
            print('Training',method,seed,flush=True);pi,vp,qq,h=learn(env,method,episodes,seed,initial,v);hist.extend(h)
            learner_rows.append(dict(method=method,seed=seed,episodes=episodes,value=vp[initial].mean(),gap=(v[initial]-vp[initial]).mean(),start_agreement=np.mean(pi[initial]==dp[initial]),learned_value_MAE=h[-1]['learned_value_MAE']))
            # Prespecified seed 17, never select best held-out-performing learner.
            if seed==17:policies[method]=pi;values[method]=vp;np.save(out/(method.replace(' ','_')+'_Q.npy'),qq)
    normal=np.full(env.n,-1,int);behavior=normal.copy()
    for s in env.legal:normal[s]=2 if env.decode(s)[2] else 4;behavior[s]=env.behavior[s]
    for name,pi in [('Always normal',normal),('Observed proxy',behavior)]:policies[name]=pi;values[name]=solve(env,pi)[0]
    result=[]
    for name,pi in policies.items():
        print('Evaluating',name,flush=True);mc,visit,ret=monte_carlo(env,pi,initial)
        agreement=sum(visit[s]*(pi[s]==dp[s]) for s in env.legal)/visit.sum()
        regret=sum(visit[s]*(v[s]-qdp[s,pi[s]]) for s in env.legal)/visit.sum()
        result.append(dict(policy=name,exact_value=values[name][initial].mean(),visitation_agreement=agreement,one_step_regret=regret,policy_value_MAE=np.mean(abs(values[name][initial]-v[initial])),**mc))
    pd.DataFrame(result).to_csv(out/'policy_metrics.csv',index=False);pd.DataFrame(hist).to_csv(out/'learning_curves.csv',index=False);pd.DataFrame(learner_rows).to_csv(out/'seed_results.csv',index=False)
    case=[]
    for sec in [4,8,12,20,40,60,120]:
        for d,p in [(3,0),(-2,1),(0,1)]:
            s=env.idx(sec//4,d,p)
            for name,pi in policies.items():case.append(dict(seconds=sec,margin=d,our_ball=p,policy=name,action=ACTIONS[pi[s]],win_value=values[name][s]))
    pd.DataFrame(case).to_csv(out/'scenarios.csv',index=False)
    validation=validate_game_outcomes(data_dir,data,env,out)
    print('Sensitivity checks',flush=True);sensitivity=[]
    for name,kwargs in [('2 second bins',{'dt':2}),('quick turnover x0.75',{'quick_turnover_multiplier':.75}),('quick turnover x1.25',{'quick_turnover_multiplier':1.25}),('FT rebound 0.05',{'ft_rebound':.05}),('FT rebound 0.25',{'ft_rebound':.25}),('accuracy minus 0.03',{'accuracy_delta':-.03}),('accuracy plus 0.03',{'accuracy_delta':.03}),('margin bound 40',{'bound':40})]:
        print(name,flush=True);ev=Environment(models,train,**kwargs);vv,pp,_=solve(ev);ii=starts(ev,test)
        common=[(s,ev.idx(env.decode(s)[0]*4//ev.dt,*env.decode(s)[1:])) for s in env.legal if abs(env.decode(s)[1])<=10]
        agree=np.mean([dp[a]==pp[b] for a,b in common]);sensitivity.append(dict(variation=name,DP_value=vv[ii].mean(),common_state_agreement=agree))
    pd.DataFrame(sensitivity).to_csv(out/'sensitivity.csv',index=False)
    summary=dict(train_rows=len(train),test_rows=len(test),episodes=episodes,seeds=SEEDS,checks=check,game_validation=validation,scope='Reduced MDP with explicit shot attempts, turnovers, free throws, rebounds, and clock class; both teams in bonus; no timeout choices; no shot location features',human_review='pending',test_status='2022-24 seasons were inspected in the prior prototype; evaluation is held-out from fitting, not a pristine untouched confirmatory test')
    (out/'summary.json').write_text(json.dumps(summary,indent=2));figures(out);print(json.dumps(summary,indent=2),flush=True)
    return summary

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--data-dir',default='data');p.add_argument('--output',default='results');p.add_argument('--episodes',type=int,default=100000);a=p.parse_args();run(a.data_dir,a.output,a.episodes)
