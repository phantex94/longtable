import unittest
import numpy as np
from mock.generate import (trading_calendar, barra_arrays, ridge_arrays, Archive,
                           emit_daily_group, make_ridge_day)
from reference.oracles import raw_wls_residual,basis_wls_residual,raw_ridge,raw_daily_statistic,mask_error
from pathlib import Path

class ReferenceTests(unittest.TestCase):
    def test_q_mask_counterexample(self):
        q=np.ones((3,1))/np.sqrt(3)
        y=np.array([1.,3.,np.nan])
        naive=y[:2]-q[:2]@(q[:2].T@y[:2])
        self.assertFalse(np.isclose(naive.sum(),0))
        actual=basis_wls_residual(q,np.ones(3),y)
        np.testing.assert_allclose(actual.residual[:2],[-1,1],atol=1e-12)
        self.assertTrue(np.isnan(actual.residual[2]))
        self.assertEqual(actual.rank,1)

    def test_wls_raw_and_basis_benign(self):
        ids,x,w,y=barra_arrays(0,30,4,6,3,.8)
        q=np.linalg.svd(np.sqrt(w)[:,None]*x,full_matrices=False)[0]
        for j in range(y.shape[1]):
            a=raw_wls_residual(x,w,y[:,j])
            b=basis_wls_residual(q,np.sqrt(w),y[:,j])
            np.testing.assert_array_equal(a.mask,b.mask)
            self.assertLessEqual(mask_error(a.residual,b.residual,y[:,j],a.mask),1e-10)
            r=a.residual[a.mask]*np.sqrt(w[a.mask])
            self.assertLess(np.linalg.norm((x[a.mask]*np.sqrt(w[a.mask])[:,None]).T@r),1e-9)

    def test_empty_zero_bad_input(self):
        x=np.zeros((3,2)); w=np.ones(3)
        self.assertEqual(raw_wls_residual(x,w,np.full(3,np.nan)).status,"EMPTY")
        zero=raw_wls_residual(x,w,np.arange(3.))
        self.assertEqual(zero.status,"EXACT_ZERO")
        np.testing.assert_allclose(zero.residual,np.arange(3.))
        with self.assertRaises(ValueError): raw_wls_residual(x,np.array([-1.,1.,1.]),np.arange(3.))
        with self.assertRaises(ValueError): raw_wls_residual(x,w,np.array([np.inf,0.,1.]))

    def test_ridge_two_day_example(self):
        x1=np.eye(2); x2=np.array([[1.,1.],[2.,1.]])
        y1=np.array([1.,2.]); y2=np.array([3.,4.])
        w1=np.array([1.,2.]); w2=np.ones(2)
        j1,n1=raw_daily_statistic(x1,y1,w1)
        j2,n2=raw_daily_statistic(x2,y2,w2)
        j=j1+j2
        np.testing.assert_array_equal(j,[[6,3,4,12],[3,4,4,11],[4,4,5,12],[12,11,12,34]])
        self.assertEqual(n1+n2,4)
        np.testing.assert_allclose(raw_ridge(np.vstack([x1,x2]),np.r_[y1,y2],np.r_[w1,w2],1)[0],[27/26,41/26])
        np.testing.assert_allclose(raw_ridge(x2,y2,w2,1)[0],[4/3,1])
        self.assertAlmostEqual(np.array([2.,-1.])@np.array([27/26,41/26]),.5)

class MockTests(unittest.TestCase):
    def test_deterministic_per_day(self):
        for f,args in [(barra_arrays,(5,16,3,6,3,.75)),(ridge_arrays,(5,16,5,.8))]:
            a=f(*args)
            b=f(*args)
            for x,y in zip(a,b):
                np.testing.assert_array_equal(x,y)

    def test_shared_masks(self):
        _,_,_,y=barra_arrays(0,12,3,6,3,.75)
        np.testing.assert_array_equal(np.isnan(y[:,0]),np.isnan(y[:,3]))
        self.assertEqual(np.isfinite(y[:,0]).sum(),9)

    def test_calendar_holiday(self):
        cal=trading_calendar(20)
        self.assertTrue(all(d.weekday()<5 for d in cal))
        self.assertNotIn("2020-01-20",[d.isoformat() for d in cal])

    def test_timing_fault_and_revision(self):
        cal=trading_calendar(20)
        a=Archive(Path("dry-only"),cal,"timing",True)
        data={"instrument_id":np.arange(4),"alpha_000":np.arange(4.)}
        emit_daily_group(a,"barra/raw_alpha",2,data,timing_target=True)
        emit_daily_group(a,"barra/raw_alpha",5,data,timing_target=True)
        emit_daily_group(a,"barra/raw_alpha",6,data,timing_target=True)
        emit_daily_group(a,"barra/raw_alpha",7,data,timing_target=True)
        missing,late,initial,revision,empty=a.first_entries
        self.assertEqual(missing["status"],"missing")
        self.assertIsNone(missing["path"])
        self.assertEqual(late["available_time"],cal[6].isoformat()+"T12:00:00+08:00")
        self.assertEqual(initial["file_day"],revision["file_day"])
        self.assertNotEqual(initial["path"],revision["path"])
        self.assertEqual(empty["status"],"committed")
        self.assertEqual(empty["row_count"],0)

    def test_label_available_only_after_gap(self):
        cal=trading_calendar(25)
        a=Archive(Path("dry-only"),cal,"base",True)
        p={"n":6,"k":3,"gap":6}
        make_ridge_day(a,0,p,261218,.8)
        label=next(e for e in a.first_entries if e["dataset"]=="ridge/label")
        self.assertEqual(label["sample_data_day"],cal[0].isoformat())
        self.assertEqual(label["available_time"],cal[6].isoformat()+"T18:00:00+08:00")

if __name__=="__main__":
    unittest.main()
