from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run(output='results'):
    R=Path(output)
    metrics=pd.read_csv(R/'full_policy_metrics.csv')
    scenarios=pd.read_csv(R/'full_scenarios.csv')
    # Figures are generated from final full-model results only.
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained');curves=pd.read_csv(R/'full_learning_curves.csv')
    for method,g in curves.groupby('method'):
     z=g.groupby('episodes').gap.agg(['mean','min','max']);ax.plot(z.index,100*z['mean'],'o-',label=method);ax.fill_between(z.index,100*z['min'],100*z['max'],alpha=.16)
    ax.axhline(1,ls='--',color='gray',label='Target gap');ax.set(xlabel='Training episodes',ylabel='Gap to exact DP in percentage points',title='Learning remains incomplete at 300000 episodes');ax.legend();fig.savefig(R/'full_learning.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout='constrained');pol=pd.read_csv(R/'full_policy_map.csv')
    for p,ax in zip([1,0],axs):
     z=pol[pol.our_ball==p].pivot(index='margin',columns='seconds',values='action_id');im=ax.imshow(z,origin='lower',aspect='auto',extent=[4,120,-9.5,9.5],cmap=plt.get_cmap('tab10',6),vmin=-.5,vmax=5.5);ax.set(title='Our ball' if p else 'Opponent ball',xlabel='Seconds remaining',ylabel='Our score margin')
    fig.colorbar(im,ax=axs,ticks=range(6),fraction=.035).ax.set_yticklabels(['quick 2','quick 3','normal','hold','defend','foul']);fig.savefig(R/'full_policy_map.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,3.8),layout='constrained');c=pd.read_csv(R/'game_calibration.csv');ax.plot([0,1],[0,1],'--',color='gray');ax.plot(c.predicted,c.observed,'o-');ax.set(xlabel='Predicted win value',ylabel='Observed win fraction',title='Game outcome calibration across 1500 held-out games',xlim=(0,1),ylim=(0,1));fig.savefig(R/'full_game_calibration.png',dpi=160);plt.close(fig)
    # Compact tables for both report and notebook.
    comparison=metrics[['policy','exact_value','simulated_value','ci_low','ci_high','visitation_agreement']].copy()
    for col in comparison.columns[1:]:comparison[col]=(100*comparison[col]).round(2)
    comparison.columns=['Policy','Exact value %','Simulated %','95% low','95% high','DP agreement %']
    comparison.to_csv(R/'report_policy_table.csv',index=False)
    case=scenarios.query('our_foul_to_give == 0 and opp_foul_to_give == 0 and our_timeouts == 1 and opp_timeouts == 1')
    case=case[((case.margin==3)&(case.our_ball==0))|((case.margin==-2)&(case.our_ball==1))|((case.margin==0)&(case.our_ball==1))]
    case=case[case.seconds.isin([8,20,60])][['seconds','margin','our_ball','action','value']].copy();case['value']=(100*case.value).round(2);case.to_csv(R/'report_scenarios.csv',index=False)
    
    c=pd.read_csv(R/'model_calibration.csv')
    if (R/'shot_location_calibration.csv').exists():c=pd.concat([c,pd.read_csv(R/'shot_location_calibration.csv')],ignore_index=True)
    fig,axs=plt.subplots(3,3,figsize=(10,9),layout='constrained')
    for ax,(name,g) in zip(axs.flat,c.groupby('model')):
     ax.plot([0,1],[0,1],'--',color='gray');ax.plot(g.predicted,g.observed,'o-');ax.set(title=name.replace('_',' '),xlim=(0,1),ylim=(0,1),xlabel='Predicted',ylabel='Observed')
    for ax in list(axs.flat)[c.model.nunique():]:ax.set_visible(False)
    fig.savefig(R/'full_transition_calibration.png',dpi=160);plt.close(fig)

if __name__=='__main__':run()
