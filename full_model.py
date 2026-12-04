"""Full proposed foul/timeout state plus a shot-clock class and shot locations."""
from pathlib import Path
from itertools import product
from math import comb
import json,time
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss,brier_score_loss
import research as r
from context import build_context

def fit_shots(shots,poss,out):
    out=Path(out);train=shots[shots.season<=2021];test=shots[shots.season>=2022]
    trials=[];folds=list(GroupKFold(5).split(train,groups=train.game))
    configs=[[],['SHOT_DISTANCE'],['SHOT_DISTANCE','t','margin','home']]
    def make(cols,C):
        transforms=[('zone',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['SHOT_ZONE_BASIC'])]
        if cols:transforms.append(('numeric',StandardScaler(),cols))
        return make_pipeline(ColumnTransformer(transforms),LogisticRegression(C=C,max_iter=1000))
    for ci,cols in enumerate(configs):
        for C in [.1,1,10]:
            losses=[]
            for tr,va in folds:
                m=make(cols,C).fit(train.iloc[tr],train.iloc[tr].SHOT_MADE_FLAG);p=m.predict_proba(train.iloc[va])[:,1];losses.append(log_loss(train.iloc[va].SHOT_MADE_FLAG,p))
            trials.append(dict(features=ci,C=C,cv_log_loss=np.mean(losses)))
    best=min(trials,key=lambda x:x['cv_log_loss']);cols=configs[best['features']]
    m=make(cols,best['C']).fit(train,train.SHOT_MADE_FLAG);p=m.predict_proba(test)[:,1]
    mle=make(cols,1e8).fit(train,train.SHOT_MADE_FLAG);pr=mle.predict_proba(train)[:,1];ll=-log_loss(train.SHOT_MADE_FLAG,pr,normalize=False);k=mle[-1].coef_.shape[1]+1
    metrics=dict(train_shots=len(train),test_shots=len(test),selected_numeric_features=cols,C=best['C'],cv_log_loss=best['cv_log_loss'],test_log_loss=log_loss(test.SHOT_MADE_FLAG,p),test_brier=brier_score_loss(test.SHOT_MADE_FLAG,p),baseline_log_loss=log_loss(test.SHOT_MADE_FLAG,np.full(len(test),train.SHOT_MADE_FLAG.mean())),unpenalized_refit_AIC=2*k-2*ll)
    joblib.dump(m,out/'shot_location_model.joblib');pd.DataFrame(trials).to_csv(out/'shot_feature_selection.csv',index=False);(out/'shot_model_metrics.json').write_text(json.dumps(metrics,indent=2))
    pd.DataFrame({'predicted':p,'observed':test.SHOT_MADE_FLAG.to_numpy(),'bin':np.minimum((p*10).astype(int),9)}).groupby('bin').agg(predicted=('predicted','mean'),observed=('observed','mean'),trials=('observed','size')).reset_index().assign(model='shot_location').to_csv(out/'shot_location_calibration.csv',index=False)
    # Location is not known when acting: integrate over train-only zone/distance bins.
    train=train.copy();train['distance_bin']=(train.SHOT_DISTANCE//4*4).astype(int)
    distribution=train.groupby(['SHOT_TYPE','SHOT_ZONE_BASIC','distance_bin']).agg(n=('game','size'),distance=('SHOT_DISTANCE','mean')).reset_index()
    distribution.to_csv(out/'shot_location_distribution.csv',index=False)
    pt=poss[poss.season<=2021]
    # Explicit and-one event model, conditional on a made field goal.
    made=pt[pt.fgm>0];and_one=float(((made.fta==1)&(made.shooting_foul>0)).mean())
    # Nonshooting foul and timeout frequencies are observational policy parameters.
    nonshoot=float((pt.NONSHOOTINGFOULSTHATRESULTEDINFTS>0).mean())
    timeout_rates={side:float((pt.loc[pt[side+'_k']>0,side+'_timeout_used'].sum()+1)/(len(pt[pt[side+'_k']>0])+2)) for side in ['own','opp']}
    timeout=pt.STARTTYPE.str.contains('Timeout',case=False,na=False)
    rates=[]
    for mask in [~timeout,timeout]:
        sub=pt[mask];rates.append((sub.fgm.sum()+1)/(sub.fga.sum()+2))
    delta=float(np.clip(rates[1]-rates[0],-.05,.05))
    extras=dict(and_one=and_one,nonshoot=nonshoot,timeout_rates=timeout_rates,timeout_accuracy_delta=delta,notes='Timeout effect is observational association, clipped at ±0.05; timeout use follows fixed empirical behavior rather than a new optimized action. The scalar and-one estimate is diagnostic; transitions use the conditional and-one GLM.')
    (out/'extra_parameters.json').write_text(json.dumps(extras,indent=2))
    return m,distribution,extras

class FullEnvironment(r.Environment):
    def __init__(self,models,train,shot_model,locations,extras,dt=4,bound=9,timeout_effect=True,quick_turnover_multiplier=1.,ft_rebound=None):
        self.models=models;self.train=train;self.dt=dt;self.bound=bound;self.nt=120//dt;self.nd=2*bound+1
        self.shape=(self.nt+1,self.nd,2,2,2,3,3,2);self.n=int(np.prod(self.shape));self.block=self.nd*144
        self.legal={};self.kernel={};self.mix={};self.behavior={};self.defense_foul_probability={};self.quick_turnover_multiplier=quick_turnover_multiplier;self.accuracy_delta=0.;self.ft_rebound=models['ft_rebound'] if ft_rebound is None else ft_rebound
        self.shot_model=shot_model;self.locations=locations;self.extras=extras;self.timeout_effect=timeout_effect
        self._build();self.rng=np.random.default_rng(188)
    def idx(self,t,d,p,fu=0,fo=0,ku=0,ko=0,c=0):
        d=min(self.bound,max(-self.bound,int(d)))+self.bound
        return (((((((int(t)*self.nd+d)*2+int(p))*2+int(fu))*2+int(fo))*3+int(ku))*3+int(ko))*2+int(c))
    def decode(self,s):
        s=int(s);c=s%2;s//=2;ko=s%3;s//=3;ku=s%3;s//=3;fo=s%2;s//=2;fu=s%2;s//=2;p=s%2;s//=2;d=s%self.nd-self.bound;t=s//self.nd
        return t,d,p,fu,fo,ku,ko,c
    def _shot_rates(self,grid):
        allrates={}
        for key in ['shot2','shot3','quick2']:
            loc=self.locations[self.locations.SHOT_TYPE.str.startswith('3PT' if key=='shot3' else '2PT')].copy()
            if key=='quick2':loc=loc[loc.SHOT_ZONE_BASIC=='Restricted Area']
            total=np.zeros(len(grid));den=loc.n.sum()
            for row in loc.itertuples():
                frame=grid.copy();frame['SHOT_ZONE_BASIC']=row.SHOT_ZONE_BASIC;frame['SHOT_DISTANCE']=row.distance
                for home in [0,1]:
                    frame['home']=home;total+=.5*row.n/den*self.shot_model.predict_proba(frame)[:,1]
            allrates[key]=total.reshape(self.nt,self.nd)
        return allrates
    def event_outcomes(self,a,rates,fdef,timeout_used):
        """Return points, retain ball, defender fouled, probability."""
        if a==5:
            if fdef:return [(0,True,True,1.)]
            return [(k,keep,True,q) for k,keep,q in self._ft_outcomes(2,rates['free_throw'])]
        tau=np.clip(rates['turnover']*(self.quick_turnover_multiplier if a in [0,1] else 1),.001,.6)
        nonshoot=min(.25,self.extras['nonshoot']);foul=rates['foul'];ft=rates['free_throw'];mix=0 if a==0 else 1 if a==1 else rates['three_mix']
        events=[(0,False,False,tau)]
        if fdef:events.append((0,True,True,(1-tau)*nonshoot))
        else:events.extend((k,keep,True,(1-tau)*nonshoot*q) for k,keep,q in self._ft_outcomes(2,ft))
        for pts,w in [(2,1-mix),(3,mix)]:
            if w==0:continue
            mass=(1-tau)*(1-nonshoot)*w
            events.extend((k,keep,True,mass*foul*q) for k,keep,q in self._ft_outcomes(pts,ft))
            key='quick2' if a==0 else 'shot2' if pts==2 else 'shot3'
            make=np.clip(rates[key]+(self.extras['timeout_accuracy_delta'] if timeout_used and self.timeout_effect else 0),.01,.99)
            live=mass*(1-foul);andone=rates['and_one']
            events.append((pts,False,False,live*make*(1-andone)))
            events.extend((pts+k,keep,True,live*make*andone*q) for k,keep,q in self._ft_outcomes(1,ft))
            events.extend([(0,True,False,live*(1-make)*rates['rebound']),(0,False,False,live*(1-make)*(1-rates['rebound']))])
        return events
    def _build(self):
        grid=pd.DataFrame([(t*self.dt,d) for t in range(1,self.nt+1) for d in range(-self.bound,self.bound+1)],columns=['t','margin'])
        pred={k:r.predict(v,grid).reshape(self.nt,self.nd) for k,v in self.models.items() if k in ['turnover','foul','rebound','free_throw','three_mix','and_one']};pred.update(self._shot_rates(grid))
        duration=self.models['duration']['fit'].predict(r.features(grid)).reshape(self.nt,self.nd)
        tr=self.train[self.train.normal_play].copy();tr['tb']=(tr.t//30).astype(int);tr['db']=(tr.margin//3).astype(int);counts=tr.groupby(['tb','db','action']).size()
        defense=self.train.copy();defense['tb']=(defense.t//30).astype(int);defense['db']=(defense.margin//3).astype(int)
        foul_counts=defense.groupby(['tb','db']).foul_proxy.agg(['sum','count'])
        # Generate outcome/time templates once per physical state and timeout choice.
        for t in range(1,self.nt+1):
            if t%10==0:print('Full MDP time slice',t,'/',self.nt,flush=True)
            for d in range(-self.bound,self.bound+1):
                for p in [0,1]:
                    margin=d if p else -d;rates={k:float(x[t-1,margin+self.bound]) for k,x in pred.items()}
                    w=np.array([counts.get((t*self.dt//30,margin//3,r.ACTIONS[a]),0)+1 for a in range(4)],float);w/=w.sum()
                    for c in [0,1]:
                        templates={}
                        for a in ([0,1,2,3] if p else [4,5]):
                            for fdef,used in product([0,1],[0,1]):
                                agg={};choices=[(a,1)] if a!=4 else list(enumerate(w))
                                for offa,weight in choices:
                                    times,probs=self.durations(t,c,offa,duration[t-1,margin+self.bound])
                                    for points,keep,foul,q in self.event_outcomes(offa,rates,fdef,used):
                                        for elapsed,pr in zip(times,probs):
                                            key=(t-int(elapsed),int(points),bool(keep),bool(foul));agg[key]=agg.get(key,0)+weight*q*pr
                                keys=list(agg);templates[a,fdef,used]=(np.array(keys,dtype=int),np.array(list(agg.values())))
                        for fu,fo,ku,ko in product([0,1],[0,1],range(3),range(3)):
                            s=self.idx(t,d,p,fu,fo,ku,ko,c);actions=[0,1,2,3] if p else [4,5];self.legal[s]=actions;self.mix[s]=w
                            key=(t*self.dt//30,margin//3)
                            fr=(foul_counts.loc[key,'sum']+1)/(foul_counts.loc[key,'count']+2) if key in foul_counts.index else float(defense.foul_proxy.mean())
                            self.defense_foul_probability[s]=float(fr)
                            self.behavior[s]=int(np.argmax(w)) if p else 5 if fr>=.5 else 4
                            offense_k=ku if p else ko;defense_k=ko if p else ku
                            po=self.extras['timeout_rates']['own'] if offense_k>0 else 0.;pd_=self.extras['timeout_rates']['opp'] if defense_k>0 else 0.
                            for a in actions:
                                allids=[];allprob=[]
                                for useo,usedef in product([0,1],[0,1]):
                                    branch=(po if useo else 1-po)*(pd_ if usedef else 1-pd_)
                                    if branch==0:continue
                                    keys,prob=templates[a,fo if p else fu,useo]
                                    nt,points,keep,foul=keys.T;nd=np.clip(d+(points if p else -points),-self.bound,self.bound)+self.bound;np_=np.where(keep,p,1-p)
                                    nfu=np.where(foul & (p==0),0,fu);nfo=np.where(foul & (p==1),0,fo)
                                    nku=ku-(useo if p else usedef);nko=ko-(usedef if p else useo)
                                    # Retained ball after a miss or nonshooting foul gets
                                    # conservative 14-second clock class. Whole-bin timing.
                                    nc=np.where(keep,1,0)
                                    ids=(((((((nt*self.nd+nd)*2+np_)*2+nfu)*2+nfo)*3+nku)*3+nko)*2+nc).astype(int)
                                    allids.append(ids);allprob.append(prob*branch)
                                ids=np.concatenate(allids);pr=np.concatenate(allprob);uid,inverse=np.unique(ids,return_inverse=True);tot=np.bincount(inverse,weights=pr);tot/=tot.sum();self.kernel[s,a]=(uid,tot)
    def reset(self,seed=None,state=None):
        if seed is not None:self.rng=np.random.default_rng(seed)
        self.state=self.idx(self.rng.integers(1,self.nt+1),self.rng.integers(-9,10),self.rng.integers(2),self.rng.integers(2),self.rng.integers(2),self.rng.integers(3),self.rng.integers(3),self.rng.integers(2)) if state is None else int(state)
        return self.state
    def step(self,a):
        if a not in self.legal.get(self.state,[]):raise ValueError('Illegal action or terminal state')
        ids,pr=self.kernel[self.state,a];self.state=int(self.rng.choice(ids,p=pr));t,d,*_=self.decode(self.state)
        return self.state,self.terminal(d) if t==0 else 0.,t==0,{}

def solve(env,policy=None,stochastic=False):
    v=np.zeros(env.n);q=np.full((env.n,6),-np.inf);pi=np.full(env.n,-1,int)
    for d,p,fu,fo,ku,ko,c in product(range(-env.bound,env.bound+1),[0,1],[0,1],[0,1],range(3),range(3),[0,1]):v[env.idx(0,d,p,fu,fo,ku,ko,c)]=env.terminal(d)
    for s,actions in env.legal.items():
        for a in actions:
            ids,pr=env.kernel[s,a];q[s,a]=pr@v[ids]
        pi[s]=actions[np.argmax(q[s,actions])] if policy is None else policy[s]
        v[s]=env.mix[s]@q[s,:4] if stochastic and env.decode(s)[2] else ((1-env.defense_foul_probability[s])*q[s,4]+env.defense_foul_probability[s]*q[s,5]) if stochastic else q[s,pi[s]]
    return v,pi,q

def starts(env,data,n=10000):
    d=data[(data.PERIOD==4)&(data.t<=120)].reset_index(drop=True);rng=np.random.default_rng(991);rows=d.iloc[rng.integers(len(d),size=n)];sides=rng.integers(2,size=n)
    return np.array([env.idx(max(1,min(env.nt,int(np.ceil(row.t/env.dt)))),int(row.margin)*(1 if p else -1),p,int(row.own_f if p else row.opp_f),int(row.opp_f if p else row.own_f),int(row.own_k if p else row.opp_k),int(row.opp_k if p else row.own_k),0) for (_,row),p in zip(rows.iterrows(),sides)])

def train(env,kind,episodes,seed,initial,dp_v,alpha=.05,decay=True):
    rng=np.random.default_rng(seed);q=np.zeros((env.n,6));counts=np.zeros_like(q);hist=[];begin=time.perf_counter()
    checkpoints=sorted(set([min(10000,episodes),min(100000,episodes),episodes]))
    for ep in range(1,episodes+1):
        s=env.reset(seed=int(rng.integers(2**31)));path=[];epsilon=max(.05,1-ep/(episodes*.8)) if decay else .1
        while True:
            actions=env.legal[s];a=int(rng.choice(actions)) if rng.random()<epsilon else actions[np.argmax(q[s,actions])]
            sp,reward,done,_=env.step(a);path.append((s,a))
            if kind=='Q-learning':
                target=reward if done else max(q[sp,b] for b in env.legal[sp]);q[s,a]+=alpha*(target-q[s,a])
            s=sp
            if done:break
        if kind=='Monte Carlo':
            for s,a in path:counts[s,a]+=1;q[s,a]+=(reward-q[s,a])/counts[s,a]
        if ep in checkpoints:
            pi=np.full(env.n,-1,int)
            for s,actions in env.legal.items():pi[s]=actions[np.argmax(q[s,actions])]
            vp,_,_=solve(env,pi);estimate=np.array([max(q[s,a] for a in env.legal[s]) for s in initial])
            hist.append(dict(method=kind,seed=seed,episodes=ep,alpha=alpha,decaying_epsilon=decay,seconds=time.perf_counter()-begin,value=vp[initial].mean(),gap=(dp_v[initial]-vp[initial]).mean(),learned_value_MAE=np.mean(abs(estimate-dp_v[initial]))))
            print(kind,seed,ep,'gap',hist[-1]['gap'],flush=True)
    return pi,vp,q,hist

def main(data_dir,out,episodes=300000):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);root=Path(data_dir)
    poss=pd.read_csv(root/'possessions_with_context.csv');shots=pd.read_csv(root/'shots_with_context.csv');models=r.fit_all(poss,out)
    ft_file=out/'ft_rebound_estimate.json'
    if not ft_file.exists():
        from measure_ft_rebound import measure
        measure(data_dir,out)
    models['ft_rebound']=json.loads(ft_file.read_text())['rate']
    models['notes']['ft_rebound']='Estimated from training-season final missed free throws followed by a resolved rebound; see ft_rebound_estimate.json.'
    joblib.dump(models,out/'transition_models.joblib')
    sm,locations,extras=fit_shots(shots,poss,out);tr=poss[poss.season<=2021];te=poss[poss.season>=2022]
    env=FullEnvironment(models,tr,sm,locations,extras);print('Solving full DP',flush=True);v,dp,qdp=solve(env);initial=starts(env,te)
    vi=np.zeros(env.n);vi[:env.block]=v[:env.block]
    for sweep in range(env.nt+1):
        previous=vi;vi=previous.copy()
        for s,actions in env.legal.items():vi[s]=max(env.kernel[s,a][1]@previous[env.kernel[s,a][0]] for a in actions)
        vi_residual=float(np.max(abs(vi-previous)))
        if vi_residual<1e-6:break
    assert np.allclose(vi,v,atol=1e-6)
    (out/'full_value_iteration_check.json').write_text(json.dumps({'sweeps':sweep+1,'residual':vi_residual,'maximum_difference_from_backward_DP':float(np.max(abs(vi-v)))},indent=2))
    # Independent Bellman residual and exact policy evaluation checks.
    residual=max(abs(v[s]-max(pr@v[ids] for a in actions for ids,pr in [env.kernel[s,a]])) for s,actions in env.legal.items());assert residual<1e-10
    assert np.allclose(solve(env,dp)[0],v)
    for (s,a),(ids,pr) in env.kernel.items():
        assert np.isclose(pr.sum(),1) and np.all(pr>=0);assert np.all(ids//env.block < s//env.block)
    policies={'DP':dp};values={'DP':v};hist=[];seedrows=[]
    # Select hyperparameters on train-only initial states, before final test reporting.
    validation_starts=starts(env,tr,2000);tuning=[]
    for kind,alpha,decay in [('Q-learning',.01,True),('Q-learning',.05,True),('Q-learning',.1,True),('Q-learning',.05,False),('Monte Carlo',.05,True),('Monte Carlo',.05,False)]:
        pp,vp,qq,h=train(env,kind,50000,331,validation_starts,v,alpha,decay);tuning.append(dict(method=kind,alpha=alpha,decay=decay,value=vp[validation_starts].mean()))
    pd.DataFrame(tuning).to_csv(out/'full_hyperparameter_selection.csv',index=False)
    for kind in ['Monte Carlo','Q-learning']:
        choice=max([x for x in tuning if x['method']==kind],key=lambda x:x['value'])
        for seed in [17,42,188]:
            pi,vp,qq,h=train(env,kind,episodes,seed,initial,v,choice['alpha'],choice['decay']);hist.extend(h);seedrows.append(h[-1])
            if seed==17:policies[kind]=pi;values[kind]=vp;np.save(out/('full_'+kind.replace(' ','_')+'_Q.npy'),qq)
    normal=np.full(env.n,-1,int);behavior=normal.copy()
    for s in env.legal:normal[s]=2 if env.decode(s)[2] else 4;behavior[s]=env.behavior[s]
    for name,pi in [('Always normal',normal),('Observed proxy',behavior)]:policies[name]=pi;values[name]=solve(env,pi)[0]
    results=[]
    for name,pi in policies.items():
        mc,visits,ret=r.monte_carlo(env,pi,initial);agree=sum(visits[s]*(pi[s]==dp[s]) for s in env.legal)/visits.sum()
        results.append(dict(policy=name,exact_value=values[name][initial].mean(),visitation_agreement=agree,policy_value_MAE=np.mean(abs(values[name][initial]-v[initial])),**mc))
    pd.DataFrame(results).to_csv(out/'full_policy_metrics.csv',index=False);pd.DataFrame(hist).to_csv(out/'full_learning_curves.csv',index=False);pd.DataFrame(seedrows).to_csv(out/'full_seed_results.csv',index=False)
    rows=[]
    for sec,d,p,fu,fo,ku,ko in product([4,8,12,20,40,60,120],[-2,0,3],[0,1],[0,1],[0,1],[0,1,2],[0,1,2]):
        s=env.idx(sec//4,d,p,fu,fo,ku,ko,0)
        rows.append(dict(seconds=sec,margin=d,our_ball=p,our_foul_to_give=fu,opp_foul_to_give=fo,our_timeouts=ku,opp_timeouts=ko,action=r.ACTIONS[dp[s]],value=v[s]))
    pd.DataFrame(rows).to_csv(out/'full_scenarios.csv',index=False)
    policy_rows=[dict(seconds=env.decode(s)[0]*4,margin=env.decode(s)[1],our_ball=env.decode(s)[2],action_id=int(dp[s]),action=r.ACTIONS[dp[s]],value=v[s]) for s in env.legal if env.decode(s)[3:]==(0,0,1,1,0)]
    pd.DataFrame(policy_rows).to_csv(out/'full_policy_map.csv',index=False)
    joblib.dump({'v':v,'dp':dp,'policies':policies,'values':values},out/'full_solutions.joblib')
    summary=dict(states=env.n,nonterminal_states=len(env.legal),transitions=len(env.kernel),bellman_residual=residual,episodes=episodes,seeds=[17,42,188],train_possessions=len(tr),test_possessions=len(te),exact_DP_value=float(v[initial].mean()),scope='All seven proposed state components, plus a fresh/rebound shot-clock class; timeout consumption follows empirical fixed behavior. Location GLM integrated over train-only location distributions. Margin clipped ±9 as proposed.')
    (out/'full_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
    validation=r.validate_game_outcomes(data_dir,poss,env,out,value_solver=solve,state_constructor=lambda row:env.idx(int(np.ceil(row.t/env.dt)),row.margin,1,row.own_f,row.opp_f,row.own_k,row.opp_k,0))
    (out/'full_game_validation.json').write_text(json.dumps(validation,indent=2))
    # Reuse main fitted parameters for prespecified time-resolution sensitivity.
    small=env;del env
    env2=FullEnvironment(models,tr,sm,locations,extras,dt=2);vv,pp,_=solve(env2);ii=starts(env2,te)
    agreement=np.mean([dp[s]==pp[env2.idx(small.decode(s)[0]*2,*small.decode(s)[1:])] for s in small.legal])
    (out/'full_time_sensitivity.json').write_text(json.dumps(dict(dt2_DP_value=float(vv[ii].mean()),common_state_agreement=float(agreement)),indent=2))
    return summary

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True);p.add_argument('--output',required=True);p.add_argument('--episodes',type=int,default=300000);a=p.parse_args();main(a.data_dir,a.output,a.episodes)
