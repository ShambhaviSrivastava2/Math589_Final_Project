"""PA08: implement these three functions. See problem.md for the exact contract."""
import numpy as np
from support import circle, circle_jacobian, newton

def good_update(H,s,y,breakdown_tol=1e-14):
    """Inverse of Broyden's good Jacobian update, or None on relative breakdown.

    Do not mutate H, s, or y. The denominator test is specified in problem.md.
    """
    #raise NotImplementedError('Implement the inverse-good update')
    v = H @ y
    scale = np.linalg.norm(s, 2) * np.linalg.norm(v, 2)
    if scale==0 or abs(s@v) <= breakdown_tol*scale:
        return None
    else:
        return H + np.outer(s - v, s @ H) / (s @ v)
    



def solve(F,x0,H0,tol=1e-10,max_iter=60,breakdown_tol=1e-14):
    """Return x, residual, status, converged, iterations, nfev, and history.

    Evaluate the initial residual. Each accepted trial costs one additional F.
    Check residual convergence before attempting the next update. H0 is supplied.
    """
    #raise NotImplementedError('Implement the local Broyden solver')
    x = x0.copy()
    H = H0.copy()
    iter = 0
    nfev = 1
    F_x = F(x)
    history = [{
        'iteration': iter,
        'residual': np.linalg.norm(F_x, np.inf),
        'step': 0}]
    status = 'max_iter'
    if not np.all(np.isfinite(F_x)):
        status = 'nonfinite'
    elif np.linalg.norm(F_x,np.inf) <= tol:
        status = "converged"
    else:
        while iter < max_iter:
            s = -H @ F_x
            x_new = x + s
            F_new = F(x_new)
            iter += 1
            nfev += 1
            history.append({
                'iteration': iter,
                'residual': np.linalg.norm(F_new, np.inf),
                'step': np.linalg.norm(s, np.inf)})
            y = F_new - F_x
            x = x_new
            F_x = F_new
            if not np.all(np.isfinite(F_x)):
                status = 'nonfinite'
                break
            if np.linalg.norm(F_x, np.inf) <= tol:
                status = 'converged'
                break
            if iter == max_iter:
                status = 'max_iter'
                break
            H_new = good_update(H,s,y,breakdown_tol)
            if H_new is None:
                status = 'breakdown'
                break
            H = H_new
    return {
        'x': x,
        'residual': F_x,
        'status': status,
        'converged': status == 'converged',
        'iterations': iter,
        'nfev': nfev,
        'history': history}
    




def experiment():
    """Return {'broyden': result, 'newton': result} on the circle example.

    Use x0=(.5,.5), H0=solve(J(x0),I), tol=1e-10, max_iter=60.
    Add njev=1 to the Broyden result for its initialization. Newton is supplied.
    """
    #raise NotImplementedError('Compare the two methods')
    x0 = np.array([0.5, 0.5])
    H0 = np.linalg.solve(circle_jacobian(x0), np.eye(2))
    broyden = solve(circle, x0, H0)
    broyden['njev'] = 1
    newton_result = newton(circle, circle_jacobian, x0)
    return {'broyden': broyden, 'newton': newton_result}
