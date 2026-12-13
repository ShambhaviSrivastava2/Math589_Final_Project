"""Final Project Code. Reuse corrected PA08/PA09 kernels with attribution."""
import numpy as np
import broyden
import bfgs
from model import model,jacobian,objective,gradient,data,TRUTH,START,physical


def fit_exact(t,z,q0):
    """Solve the square noiseless residual system; initialize H0 from jacobian.

    Use Broyden tol=1e-10, max_iter=100, and add njev=1 for initialization.
    Return the PA08 solver dictionary. See problem.md for the contract.
    """
    #raise NotImplementedError('Connect Broyden to exact calibration')
    H0 = np.linalg.solve(jacobian(q0, t), np.eye(len(q0)))
    F = lambda q: model(q, t) - z
    result = broyden.solve(F, q0, H0, tol=1e-10, max_iter=100)
    result["njev"] = 1
    return result



def fit_noisy(t,z,q0):
    """Minimize the supplied sum-of-squares objective; tol=1e-8, max_iter=500.

    Return the PA09 solver dictionary, preserving failure status.
    """
    #raise NotImplementedError('Connect BFGS to noisy fitting')
    f = lambda q: objective(q, t, z)
    g = lambda q: gradient(q, t, z)
    return bfgs.solve(f,g,q0,tol=1e-8,max_iter=500)



def diagnostics(q,t,z,truth):
    """Compute residual/objective/gradient, Jacobian singular values/condition,
    relative physical-parameter error, and RMS noiseless prediction error.
    """
    #raise NotImplementedError('Compute independent diagnostics')
    return {
    "residual_norm" : np.linalg.norm(model(q,t)-z, 2),
    "objective" : objective(q,t,z),
    "gradient_norm" : np.linalg.norm(gradient(q,t,z), np.inf),
    "singular_values" : (singular_values := np.linalg.svd(jacobian(q,t), compute_uv=False)),
    "condition" : singular_values[0]/singular_values[-1],
    "parameter_error" : np.linalg.norm(physical(q)-physical(truth), 2) / np.linalg.norm(physical(truth)),
    "prediction_error" : np.sqrt(np.mean((model(q, t)-model(truth, t))**2)) }
    



def gradient_check(q,t,z,direction,steps):
    """Normalize direction; return absolute centered-difference errors for steps."""
    #raise NotImplementedError('Verify the supplied analytic gradient')
    direction = direction / np.linalg.norm(direction, 2)
    true_gradient = gradient(q,t,z) @ direction
    gradient_error = []
    for step in steps:
        numerical_gradient = (objective(q + step*direction,t,z) - 
                              objective(q - step*direction,t,z)) / (2 * step)
        gradient_error.append(abs(numerical_gradient - true_gradient))
    return np.array(gradient_error)
    



def run_case(T,seed,sigma=.001,q0=None):
    """Fit the supplied 40-point data, then return diagnostics and solver metadata.

    Default q0=START. Required additional keys: T,seed,sigma,status,converged,
    iterations,nfev,ngev,q. Preserve failures in the experimental record.
    """
    #raise NotImplementedError('Assemble a reproducible experiment record')
    if q0 is None:
        q0 = START
    t, z = data(T=T, seed=seed, sigma=sigma, n=40)
    result = fit_noisy(t, z, q0)
    q = result["x"]
    record = diagnostics(q, t, z, TRUTH)
    record.update({
        "T": T,
        "seed": seed,
        "sigma": sigma,
        "q": q,
        "status": result["status"],
        "converged": result["converged"],
        "iterations": result["iterations"],
        "nfev": result["nfev"],
        "ngev": result["ngev"] })
    return record

