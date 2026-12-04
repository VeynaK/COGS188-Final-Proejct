import unittest
import numpy as np
import pandas as pd
from data import clean_season
from research import binomial_scores,binomial_rows,Environment
from full_model import FullEnvironment,solve

class DataTests(unittest.TestCase):
    def row(self,**changes):
        d=dict(ENDTIME='00:04',EVENTS=r'MISS A Free Throw 1 of 2\nA Free Throw 2 of 2\n',FG2A=0,FG2M=0,FG3A=0,FG3M=0,GAMEDATE='2023-01-01',GAMEID=1,NONSHOOTINGFOULSTHATRESULTEDINFTS=1,OFFENSIVEREBOUNDS=0,OPPONENT='B',PERIOD=4,SHOOTINGFOULSDRAWN=0,STARTSCOREDIFFERENTIAL=-2,STARTTIME='00:07',STARTTYPE='Off Dead Ball',TURNOVERS=0,DESCRIPTION='a',URL='');d.update(changes);return d
    def test_duplicate_possession_and_ft(self):
        d,_=clean_season(pd.DataFrame([self.row(),self.row(DESCRIPTION='b')]),2023);self.assertEqual(len(d),1);self.assertEqual(d.iloc[0].points,1)
    def test_missing_event_quarantined(self):
        d,a=clean_season(pd.DataFrame([self.row(EVENTS=None)]),2023);self.assertEqual(len(d),0);self.assertEqual(a['excluded_late_possessions'],1)
    def test_counts_match_expanded_bernoulli(self):
        p=np.array([.25,.8]);n=np.array([4,5]);y=np.array([1,4]);loss,brier=binomial_scores(p,n,y)
        yy=np.array([1,0,0,0,1,1,1,1,0]);pp=np.r_[np.repeat(.25,4),np.repeat(.8,5)]
        self.assertAlmostEqual(brier,float(np.mean((yy-pp)**2)));self.assertAlmostEqual(loss,float(np.mean(-yy*np.log(pp)-(1-yy)*np.log(1-pp))))
    def test_rebound_opportunities_include_turnover_chance(self):
        d=pd.DataFrame({'normal_play':[True,True],'fga':[2,0],'TURNOVERS':[1,1],'shooting_foul':[0,0],'fgm':[0,0]})
        _,n,y=binomial_rows(d,'turnover');np.testing.assert_array_equal(n,[3,1]);np.testing.assert_array_equal(y,[1,1])

class RulesTests(unittest.TestCase):
    def env(self):
        e=FullEnvironment.__new__(FullEnvironment);e.bound=9;e.nd=19;e.dt=4;e.nt=30;e.shape=(31,19,2,2,2,3,3,2);e.n=int(np.prod(e.shape));e.models={'quick_seconds':4};e.quick_turnover_multiplier=1.;e.ft_rebound=.15;e.timeout_effect=True;e.extras={'nonshoot':.05,'timeout_accuracy_delta':.02};return e
    def rates(self):return dict(turnover=.1,foul=.1,free_throw=.8,three_mix=.4,shot2=.5,shot3=.35,quick2=.6,rebound=.25,and_one=.03)
    def test_encode_decode(self):
        e=self.env()
        for state in [(30,9,1,1,0,2,1,1),(1,-9,0,0,1,0,2,0),(0,0,1,0,0,0,0,0)]:self.assertEqual(e.decode(e.idx(*state)),state)
    def test_foul_to_give_no_free_throws(self):
        e=self.env();self.assertEqual(e.event_outcomes(5,self.rates(),1,0),[(0,True,True,1.)])
    def test_bonus_foul_expected_points(self):
        e=self.env();events=e.event_outcomes(5,self.rates(),0,0);self.assertAlmostEqual(sum(x[3] for x in events),1.);self.assertAlmostEqual(sum(x[0]*x[3] for x in events),1.6)
    def test_only_last_ft_miss_can_rebound(self):
        e=self.env();events=e._ft_outcomes(2,.8);self.assertAlmostEqual(sum(q for _,keep,q in events if keep),.2*.15)
    def test_all_strategy_probabilities_sum_to_one(self):
        e=self.env()
        for a in [0,1,2,3,5]:
            for f in [0,1]:
                for used in [0,1]:
                    ev=e.event_outcomes(a,self.rates(),f,used);self.assertAlmostEqual(sum(x[3] for x in ev),1.);self.assertTrue(all(x[3]>=0 for x in ev))
    def test_shot_duration_respects_clock(self):
        e=self.env()
        for t in [1,2,10,30]:
            for c in [0,1]:
                for a in [0,1,2,3]:
                    values,p=e.durations(t,c,a,12);self.assertTrue(np.all(values<=t));self.assertTrue(np.all(values*4<=(24 if c==0 else 14)));self.assertAlmostEqual(p.sum(),1.)
    def test_chosen_quick_action_still_has_turnover(self):
        e=self.env()
        for a in [0,1]:self.assertEqual(e.event_outcomes(a,self.rates(),0,0)[0],(0,False,False,.1))

if __name__=='__main__':unittest.main()
