"""Readout alignment tests with a synthetic clock, no personal replay data."""
import unittest
import numpy as np
from scripts.cnn_sv35_replay_lag27 import stats, normal


class ReadoutTest(unittest.TestCase):
    def test_lag_direction_and_boundaries(self):
        time=np.arange(0,1251,250)
        r=np.tile(np.arange(len(time)),(3,1))
        signals=np.tile(r[0],(5,1))
        _,_,v,f,valid=stats((time,None,r,signals),.25,[-250,0,250])
        np.testing.assert_array_equal(valid,[False,True,True,True,False])
        np.testing.assert_array_equal(v['mean'][:,2],[3,2,1])
        np.testing.assert_allclose(f['root'],np.arange(5)-.4,atol=1e-6)

    def test_chord_and_gap(self):
        time=np.array([0,0,200,500,750])
        r=np.tile([0.,0.,2.,1.,1.],(3,1))
        _,_,v,f,valid=stats((time,None,r,np.tile(r[0],(5,1))),.25,[0])
        np.testing.assert_array_equal(valid,[True,False,True])
        np.testing.assert_array_equal(v['nps'][0],[3,0,1])
        self.assertAlmostEqual(f['root'][0],2-.4*np.sqrt(3),places=6)
        self.assertAlmostEqual(f['top'][0],2)
        self.assertAlmostEqual(v['mean'][0,0],2/3)

    def test_rank_ties(self):
        a=normal(np.array([[1.,1.],[1.,2.],[1.,2.]]))
        np.testing.assert_array_equal(a[:,0],0.)
        np.testing.assert_allclose(a[:,1],np.array([-2,1,1])/np.sqrt(6))


if __name__=='__main__':
    unittest.main()
