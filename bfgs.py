"""PA09: implement these three functions. See problem.md for the exact contract."""
import numpy as np
from support import (strong_wolfe, steepest_descent, quadratic, quadratic_gradient,
                     rosenbrock, rosenbrock_gradient)

def inverse_update(H,s,y,curvature_tol=1e-12):
    """Return inverse BFGS, or a copy of H if the relative curvature test fails.

    Do not mutate inputs. Use the formula and skip criterion in problem.md.
    """
    #raise NotImplementedError('Implement the inverse-BFGS update')
    ys = y @ s
    scale = np.linalg.norm(y) * np.linalg.norm(s)
    if scale == 0 or ys <= curvature_tol * scale:
        return H.copy()
    rho = 1 / ys
    V = np.eye(len(s)) - rho * np.outer(s, y)
    return V @ H @ V.T + rho * np.outer(s, s)





def solve(f,g,x0,H0=None,tol=1e-8,max_iter=200,line_search=strong_wolfe,curvature_tol=1e-12):
    """Integrate inverse BFGS with the supplied line search.

    Return x, objective, gradient, status, converged, iterations, nfev, ngev,
    and history. Count all f/g calls, including those inside line_search.
    H0 defaults to I. Check convergence initially and after accepted steps.
    Use the callable passed in line_search; tests also supply a failure stub.
    """
    #raise NotImplementedError('Implement BFGS with the supplied line search')
    
    ### status = converged, max_iter, line_search_failed, not_descent (if g@p>=0), and nonfinite
    # x = np.array(x0, dtype=float, copy=True)
    # H = H0.copy() if H0 is not None else np.eye(len(x))
    # f_x = f(x)
    # g_x = g(x)
    # # objective = f(x) , gradient = g(x)
    # g_norm = np.linalg.norm(g_x, np.inf) 
    # iterations = 0
    # nfev, gfev = 1, 1
    # x_new, f_new, g_new, g_norm_new, = x, f_x, g_x, g_norm, 
    # history = [{"iteration": iterations, "objective": f_new, "gradient_norm": g_norm_new, "step": 0,
    #             "curvature": None, "skipped": False}]
    # result = {"x": x_new, "objective": f_new, "gradient": g_new, "status": None, "converged": False,
    #             "iterations": iterations, "nfev": nfev, "gfev": gfev, "history": history}
    # x_new, f_new, H_new = x, f, H
    # while True:
    #     p=-H@g
    #     alpha = line_search(f_counted,g_counted,x,p,f_x,g_x)
    x = np.array(x0, dtype=float, copy=True)
    H = np.eye(len(x)) if H0 is None else H0.copy()

    iterations = 0
    nfev = 0
    ngev = 0
    history = []

    def f_counted(x):
        nonlocal nfev
        nfev += 1
        return f(x)

    def g_counted(x):
        nonlocal ngev
        ngev += 1
        return g(x)

    fx = f_counted(x)
    gx = g_counted(x)

    history.append({
        "iteration": 0,
        "objective": fx,
        "gradient_norm": np.linalg.norm(gx, np.inf),
        "step": 0,
        "curvature": None,
        "skipped": False
    })

    while True:

        if not (np.isfinite(fx) and np.all(np.isfinite(gx))
                and np.all(np.isfinite(x)) and np.all(np.isfinite(H))):
            status = "nonfinite"
            break

        if np.linalg.norm(gx, np.inf) <= tol:
            status = "converged"
            break

        if iterations >= max_iter:
            status = "max_iter"
            break

        p = -H @ gx
        gp = gx @ p

        if not (np.all(np.isfinite(p)) and np.isfinite(gp)):
            status = "nonfinite"
            break

        if gp >= 0:
            status = "not_descent"
            break

        alpha = line_search(f_counted, g_counted, x, p, fx, gx)

        if alpha is None:
            status = "line_search_failed"
            break

        if not np.isfinite(alpha):
            status = "nonfinite"
            break

        x_new = x + alpha * p
        f_new = f_counted(x_new)
        g_new = g_counted(x_new)

        s = x_new - x
        y = g_new - gx

        ys = y @ s
        scale = np.linalg.norm(y) * np.linalg.norm(s)
        skipped = bool(scale == 0 or ys <= curvature_tol * scale)

        H = inverse_update(H, s, y, curvature_tol)

        x, fx, gx = x_new, f_new, g_new
        iterations += 1

        history.append({
            "iteration": iterations,
            "objective": fx,
            "gradient_norm": np.linalg.norm(gx, np.inf),
            "step": np.linalg.norm(s, np.inf),
            "curvature": ys,
            "skipped": skipped
        })

    return {
        "x": x,
        "objective": fx,
        "gradient": gx,
        "status": status,
        "converged": status == "converged",
        "iterations": iterations,
        "nfev": nfev,
        "ngev": ngev,
        "history": history
    }





def experiment():
    """Return quadratic and rosenbrock dictionaries, each with bfgs and steepest.

    Starts: (2,-1) for quadratic, (-1.2,1) for Rosenbrock.
    Use tol=1e-8 and max_iter=200 for both methods. Steepest descent is supplied.
    Keep failure results: exhausting 200 steps is valid evidence, not a zero.
    """
    #raise NotImplementedError('Compare BFGS with steepest descent')

    xq = np.array([2.0, -1.0])
    xr = np.array([-1.2, 1.0])
    return {
        "quadratic": {
            "bfgs": solve(quadratic, quadratic_gradient, xq,
                          tol=1e-8, max_iter=200),
            "steepest": steepest_descent(quadratic, quadratic_gradient, xq,
                                        tol=1e-8, max_iter=200)
        },
        "rosenbrock": {
            "bfgs": solve(rosenbrock, rosenbrock_gradient, xr,
                          tol=1e-8, max_iter=200),
            "steepest": steepest_descent(rosenbrock, rosenbrock_gradient, xr,
                                        tol=1e-8, max_iter=200)
        }
    }
