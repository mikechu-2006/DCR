import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from scripts import cnn_sv35_du_oracle as oracle


def toy():
    return oracle.Problem(5,np.array([0,1,2,2,3,2]),np.array([1,2,0,0,2,1]),
                          np.array([1.,1.,1.,.5,0.,1.]),np.array([1.,.4,.9,2.,1.5,.2]))


def test_gradient_and_direct_loss():
    problem = toy()
    theta = problem.pack(np.array([.6,-1.1,.3,0.,0.]),np.array([.2,-.2,.3,-.4,0.]),.17)
    value,grad = problem.fun(theta)
    np.testing.assert_allclose(value,problem.check(theta)[0],atol=1e-14,rtol=0.)
    numeric = approx_derivative(lambda x:problem.fun(x)[0],theta,method="3-point",abs_step=1e-6)
    np.testing.assert_allclose(grad,numeric,atol=1e-8,rtol=1e-6)


def test_separated_saturated_limit():
    p = toy()
    assert p.sep.sum() == 1
    value,_ = p.check(p.pack(0.,0.,.125))
    assert value == pytest.approx((1-p.mass)*np.log(2)+p.mass*np.logaddexp(0.,-8.))


@pytest.mark.parametrize("data",["a995","nocap"])
@pytest.mark.parametrize("mode",["full","dan"])
def test_results(data,mode):
    path = oracle.OUT/f"du_{data}_{mode}.json"
    if not path.exists():
        pytest.skip("No aggregate results")
    x = oracle.e.read(path)
    assert x["source"] == oracle.e.sha(oracle.__file__)
    assert x["reference"] == oracle.e.sha(oracle.OUT/"summary.json")
    fits = x["fits"]
    assert fits["du_sat"]["best"]["nll"] <= fits["d_sat"]["best"]["nll"]
    for k in ("du_sat","du_sat_fixed"):
        assert abs(fits[k]["best"]["nll"]-x["sensitivity"][k]["nll"]) < 1e-4
        assert fits[k]["best"]["max_abs_d"] <= 40.00001
