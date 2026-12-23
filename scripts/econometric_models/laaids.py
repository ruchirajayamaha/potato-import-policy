"""
Iterated Seemingly Unrelated Regressions (ITSUR) for 3-good LA-AIDS.
"""
import numpy as np


def fit_laaids_itsur(w, lnp, lnX, wbar, max_iter=500, tol=1e-12, impose_symmetry=True):
    """
    Iterated SUR estimator for the LA-AIDS with n=3 goods.

    Algorithm:
    1. Drop good M (good index 2). Estimate equations for goods N (0) and B (1).
    2. Impose homogeneity through relative prices: replace ln(p_j) with ln(p_j/p_M).
    3. Start with equation-by-equation OLS to get initial Sigma_hat.
    4. Iterate restricted GLS:
       theta_R = theta_U - A @ R' @ inv(R @ A @ R') @ R @ theta_U
       A = inv(X' (Sigma^{-1} kron I_T) X)
       Until max|Delta Sigma| < 1e-12
    5. Recover alpha_M, beta_M, gamma_iM by adding-up and homogeneity.

    Args:
        w: (T, 3) array of budget shares [w_N, w_B, w_M]
        lnp: (T, 3) array of log prices [ln p_N, ln p_B, ln p_M]
        lnX: (T,) array of log group expenditure
        wbar: (3,) mean shares for fixed-weight Stone index
        max_iter: maximum ITSUR iterations
        tol: convergence tolerance on max|Delta Sigma|
        impose_symmetry: if True, impose gamma_NB = gamma_BN

    Returns:
        params: dict with keys 'alpha' (3,), 'beta' (3,), 'gamma' (3,3)
        V_R: restricted parameter covariance matrix
        Sigma: (2,2) error covariance of the estimated equations
        iter_count: number of iterations to convergence
    """
    T, n = w.shape
    assert n == 3, "3-good system required"

    # Work with goods 0 (N) and 1 (B), drop good 2 (M)
    n_eq = 2  # equations to estimate

    # Dependent variables: w_N, w_B (stacked)
    y = np.column_stack([w[:, 0], w[:, 1]])  # (T, 2)

    # Fixed-weight Stone index
    lnPs = lnp @ wbar  # (T,)

    # Independent variables for each equation (homogeneity imposed):
    # w_i = alpha_i + gamma_i1*ln(p_1/p_3) + gamma_i2*ln(p_2/p_3) + beta_i*(lnX - lnPs) + eps_i
    # Relative prices (homogeneity): ln(p_j/p_M) for j in {N, B}
    lnp_rel = np.column_stack([
        lnp[:, 0] - lnp[:, 2],  # ln(p_N/p_M)
        lnp[:, 1] - lnp[:, 2],  # ln(p_B/p_M)
    ])  # (T, 2)

    real_exp = lnX - lnPs  # (T,) deflated expenditure

    # Build regressor matrix for each equation:
    # [1, ln(p_N/p_M), ln(p_B/p_M), (lnX - lnPs)]
    X_single = np.column_stack([np.ones(T), lnp_rel, real_exp])  # (T, 4)
    K = X_single.shape[1]  # 4 regressors per equation
    if np.linalg.matrix_rank(X_single) < K:
        raise ValueError("Three-good demand requires independently varying relative prices and expenditure")

    # Equation-by-equation OLS for initial Sigma
    betas_ols = []
    resids_ols = []
    for eq in range(n_eq):
        b = np.linalg.lstsq(X_single, y[:, eq], rcond=None)[0]
        betas_ols.append(b)
        resids_ols.append(y[:, eq] - X_single @ b)

    resids = np.column_stack(resids_ols)  # (T, 2)
    Sigma = (resids.T @ resids) / T

    # Build the restriction matrix for symmetry
    # Unrestricted parameter vector (stacked): [alpha_N, gamma_N1, gamma_N2, beta_N, alpha_B, gamma_B1, gamma_B2, beta_B]
    # Indices:                                  [0,       1,        2,        3,      4,       5,        6,        7]
    # Symmetry: gamma_NB = gamma_BN => param[2] = param[5]
    # R @ theta = 0 => [0, 0, 1, 0, 0, -1, 0, 0] @ theta = 0

    if impose_symmetry:
        R = np.array([[0, 0, 1, 0, 0, -1, 0, 0]], dtype=float)  # (1, 8)
        r = np.array([0.0])  # R @ theta = r
    else:
        R = None

    # Iterate SUR
    # Build the stacked system: Y = X_block @ theta + eps
    # where X_block = I_2 kron X_single  (block diagonal)
    # Y = vec([y_N, y_B]) stacked as [y_N; y_B] (2T, 1)

    Y_stacked = y.T.ravel()  # (2T,) = [y_N(1),...,y_N(T), y_B(1),...,y_B(T)]

    # Block diagonal regressor
    X_block = np.zeros((n_eq * T, n_eq * K))
    for eq in range(n_eq):
        X_block[eq*T:(eq+1)*T, eq*K:(eq+1)*K] = X_single

    theta = None

    for iteration in range(1, max_iter + 1):
        # GLS weight matrix: Sigma^{-1} kron I_T
        Sigma_inv = np.linalg.inv(Sigma)
        Omega_inv = np.kron(Sigma_inv, np.eye(T))  # (2T, 2T)

        # Unrestricted GLS
        XOX = X_block.T @ Omega_inv @ X_block  # (2K, 2K)
        XOY = X_block.T @ Omega_inv @ Y_stacked  # (2K,)
        A_mat = np.linalg.pinv(XOX)  # (2K, 2K)
        theta_U = A_mat @ XOY  # (2K,)

        # Apply restrictions if symmetry imposed
        if R is not None:
            # theta_R = theta_U - A @ R' @ inv(R @ A @ R') @ (R @ theta_U - r)
            AR = A_mat @ R.T  # (2K, 1)
            RAR = R @ AR  # (1, 1)
            RAR_inv = np.linalg.pinv(RAR)
            theta = theta_U - AR @ RAR_inv @ (R @ theta_U - r)
            V_R = A_mat - AR @ RAR_inv @ AR.T
        else:
            theta = theta_U
            V_R = A_mat

        # Compute residuals and update Sigma
        resid_stacked = Y_stacked - X_block @ theta
        resid_mat = resid_stacked.reshape(n_eq, T).T  # (T, 2)
        new_Sigma = (resid_mat.T @ resid_mat) / T

        if np.max(np.abs(new_Sigma - Sigma)) < tol:
            Sigma = new_Sigma
            break

        Sigma = new_Sigma

    iter_count = iteration

    # Extract parameters
    # theta = [alpha_N, gamma_N_N/M, gamma_N_B/M, beta_N, alpha_B, gamma_B_N/M, gamma_B_B/M, beta_B]
    alpha_N, g_NN_rel, g_NB_rel, beta_N = theta[0:4]
    alpha_B, g_BN_rel, g_BB_rel, beta_B = theta[4:8]

    # Recover full gamma matrix from relative-price coefficients
    # With homogeneity: gamma_iN + gamma_iB + gamma_iM = 0
    # The regression coefficients on ln(p_j/p_M) are gamma_ij (j=N,B)
    # gamma_iM = -(gamma_iN + gamma_iB)
    gamma = np.zeros((3, 3))
    gamma[0, 0] = g_NN_rel
    gamma[0, 1] = g_NB_rel
    gamma[0, 2] = -(g_NN_rel + g_NB_rel)
    gamma[1, 0] = g_BN_rel
    gamma[1, 1] = g_BB_rel
    gamma[1, 2] = -(g_BN_rel + g_BB_rel)

    # Adding-up for gamma (column sums = 0): gamma_M_j = -(gamma_N_j + gamma_B_j)
    gamma[2, 0] = -(gamma[0, 0] + gamma[1, 0])
    gamma[2, 1] = -(gamma[0, 1] + gamma[1, 1])
    gamma[2, 2] = -(gamma[0, 2] + gamma[1, 2])

    # Adding-up for alpha and beta
    alpha = np.array([alpha_N, alpha_B, 1.0 - alpha_N - alpha_B])
    beta = np.array([beta_N, beta_B, -(beta_N + beta_B)])

    params = {
        'alpha': alpha,
        'beta': beta,
        'gamma': gamma,
    }

    return params, V_R, Sigma, iter_count


def fit_laaids_3sls(w, lnp, lnX, wbar, instruments):
    """Fit the two retained share equations of a three-good IV system.

    Both equations use the same regressors and instruments, so system GLS on
    the projected regressors gives the same coefficients as equationwise 2SLS.
    The covariance allows contemporaneously correlated equation errors and
    assumes a constant cross-equation covariance over time. This routine imposes
    adding-up and price homogeneity. It is outside the published two-good fit.
    """
    w, lnp = np.asarray(w, dtype=float), np.asarray(lnp, dtype=float)
    lnX, wbar = np.asarray(lnX, dtype=float), np.asarray(wbar, dtype=float)
    if w.ndim != 2 or w.shape[1] != 3 or lnp.shape != w.shape:
        raise ValueError("Three matching price and budget-share series are required")
    n = len(w)
    if lnX.shape != (n,) or wbar.shape != (3,):
        raise ValueError("Expected one expenditure per month and one weight per good")
    z = np.asarray(instruments, dtype=float)
    if z.ndim == 1:
        z = z[:, None]
    if z.ndim != 2 or z.shape[0] != n:
        raise ValueError("Instruments must align with the months of the demand data")

    x = np.column_stack((np.ones(n), lnp[:, :2] - lnp[:, [2]], lnX - lnp @ wbar))
    # Include the exogenous intercept even if the caller supplied excluded instruments only.
    z = np.column_stack((np.ones(n), z))
    if not all(np.isfinite(a).all() for a in (w, x, z)):
        raise ValueError("Share, regressor and instrument values must be finite")
    first_stage, _, rank_z, _ = np.linalg.lstsq(z, x, rcond=None)
    projected = z @ first_stage
    if rank_z < x.shape[1] or np.linalg.matrix_rank(projected) < x.shape[1]:
        raise ValueError("Instruments do not identify all relative-price and expenditure coefficients")

    theta = np.linalg.lstsq(projected, w[:, :2], rcond=None)[0]
    residuals = w[:, :2] - x @ theta
    sigma = residuals.T @ residuals / n
    covariance = np.kron(sigma, np.linalg.inv(projected.T @ projected))
    gamma_top = theta[1:3].T
    gamma_top = np.column_stack((gamma_top, -gamma_top.sum(axis=1)))
    params = {
        'alpha': np.r_[theta[0], 1 - theta[0].sum()],
        'beta': np.r_[theta[3], -theta[3].sum()],
        'gamma': np.vstack((gamma_top, -gamma_top.sum(axis=0))),
    }
    diagnostics = {
        'n_equations': 2,
        'n_instruments': int(rank_z),  # Independent columns per equation, including the intercept.
        'hansen_j': None, 'hansen_j_df': None,  # No system overidentification test is implemented.
    }
    return params, covariance, diagnostics
