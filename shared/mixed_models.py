"""
mixed_models.py -- crossed Subject x Texture linear mixed models (statsmodels).

Used by the mixed-model statistics (Statistics/), the participant variance
component of Supplementary Figure 2 and the texture dependence of the force
angle (Supplementary Figure 7).

Crossed random effects are fit by giving statsmodels a single group containing
all rows and declaring Subject and Texture as variance components. p-values on
fixed effects are Wald z tests.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats


def fit_crossed(df, formula, random_slope_for=None, reml=True):
    """
    Fit `formula` with crossed Subject and Texture random intercepts
    (+ an uncorrelated Subject random slope for `random_slope_for`).

    Returns (result, vc_names) or (None, None) if the fit fails.
    """
    d = df.copy()
    d['_all'] = 1
    d['Subject'] = d['Subject'].astype(str)
    d['Texture'] = d['Texture'].astype(str)

    vc = {'Subject': '0 + C(Subject)', 'Texture': '0 + C(Texture)'}
    if random_slope_for is not None:
        vc['Subject_slope'] = f'0 + C(Subject):{random_slope_for}'

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            md = smf.mixedlm(formula, data=d, groups=d['_all'],
                             re_formula='0', vc_formula=vc)
            res = md.fit(reml=reml, method=['lbfgs', 'bfgs', 'powell'])
            return res, vc_names_of(md, vc)
        except Exception as exc:                                # noqa: BLE001
            print(f'    crossed fit failed ({exc})')
            if random_slope_for is not None:
                print('    retrying without the random slope')
                return fit_crossed(df, formula, random_slope_for=None,
                                   reml=reml)
            # Fallback: some statsmodels builds reject re_formula='0'. Use
            # Subject as the grouping factor with a random intercept and keep
            # Texture as a variance component. Note this nests Texture within
            # Subject instead of crossing them, so the texture variance is no
            # longer directly comparable; the printed warning flags it.
            print('    falling back to groups=Subject with Texture nested '
                  '(NOT crossed) -- report this model as approximate')
            try:
                md = smf.mixedlm(formula, data=d, groups=d['Subject'],
                                 re_formula='1',
                                 vc_formula={'Texture': '0 + C(Texture)'})
                res = md.fit(reml=reml, method=['lbfgs', 'bfgs', 'powell'])
                return res, vc_names_of(md, {'Texture': ''})
            except Exception as exc2:                           # noqa: BLE001
                print(f'    fallback also failed ({exc2})')
                return None, None


def vc_names_of(model, vc_formula):
    """
    Variance-component names in the order statsmodels stores them (older
    versions sort vc_formula keys, newer ones keep insertion order).
    """
    names = getattr(getattr(model, 'exog_vc', None), 'names', None)
    return list(names) if names else list(vc_formula.keys())


def variance_summary(res, vc_names, label):
    """Extract variance components, residual variance and ICCs from a fit."""
    if res is None:
        return {'Model': label}
    vcomp = np.atleast_1d(np.asarray(res.vcomp, float))
    out = {'Model': label, 'Residual var': float(res.scale),
           'logLik': float(res.llf), 'N obs': int(res.nobs)}
    total = float(res.scale)

    named = list(zip(vc_names or [], vcomp))
    # A random intercept fitted through `groups` (the fallback path) shows up in
    # cov_re rather than vcomp; fold it in under the grouping factor's name.
    if res.model.k_re > 0:
        named.insert(0, ('Subject', float(np.asarray(res.cov_re)[0, 0])))

    for name, v in named:
        out[f'Var {name}'] = float(v)
        total += float(v)
    for name, v in named:
        out[f'ICC {name}'] = float(v) / total if total > 0 else np.nan
    out['Total var'] = total
    return out


def pick_variance(vs):
    """Compact variance/ICC subset for the per-model summary row."""
    keys = ['Var Subject', 'Var Texture', 'Var Subject_slope', 'Residual var',
            'ICC Subject', 'ICC Texture']
    return {k: vs.get(k, np.nan) for k in keys}


def lrt_drop_component(df, formula, drop='Subject'):
    """
    Likelihood-ratio test for one variance component, fixed effects held fixed.

    REML likelihoods are comparable because the fixed-effect structure is
    identical between the two models. The chi2(1) p-value is halved because the
    null sits on the boundary of the parameter space.
    """
    d = df.copy()
    d['_all'] = 1
    d['Subject'] = d['Subject'].astype(str)
    d['Texture'] = d['Texture'].astype(str)

    full_vc = {'Subject': '0 + C(Subject)', 'Texture': '0 + C(Texture)'}
    reduced_vc = {k: v for k, v in full_vc.items() if k != drop}

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            full = smf.mixedlm(formula, data=d, groups=d['_all'],
                               re_formula='0', vc_formula=full_vc
                               ).fit(reml=True, method=['lbfgs', 'bfgs'])
            red = smf.mixedlm(formula, data=d, groups=d['_all'],
                              re_formula='0', vc_formula=reduced_vc
                              ).fit(reml=True, method=['lbfgs', 'bfgs'])
        except Exception as exc:                                # noqa: BLE001
            print(f'    LRT failed: {exc}')
            return {'LRT chi2': np.nan, 'LRT p': np.nan}

    chi2 = 2.0 * (full.llf - red.llf)
    chi2 = max(chi2, 0.0)
    p = 0.5 * stats.chi2.sf(chi2, 1)
    return {'LRT chi2': float(chi2), 'LRT p': float(p), 'LRT df': 1,
            'LRT component': drop}


def term_row(res, term, extra=None):
    """beta, SE, z, p and 95% CI of one fixed-effect term."""
    row = dict(extra or {})
    if res is None or term not in res.params.index:
        row.update({'beta': np.nan, 'se': np.nan, 'z': np.nan, 'p': np.nan,
                    'CI low': np.nan, 'CI high': np.nan, 'N trials': np.nan})
        return row
    ci = res.conf_int()
    row.update({
        'beta': float(res.params[term]),
        'se': float(res.bse[term]),
        'z': float(res.tvalues[term]),
        'p': float(res.pvalues[term]),
        'CI low': float(ci.loc[term, 0]),
        'CI high': float(ci.loc[term, 1]),
        'N trials': int(res.nobs),
    })
    return row


def zscore(series):
    v = pd.to_numeric(series, errors='coerce')
    sd = v.std()
    return (v - v.mean()) / sd if sd and sd > 0 else v * np.nan


def nakagawa_r2(res):
    """
    Marginal R^2 (fixed effects only) and conditional R^2 (fixed + random),
    following Nakagawa & Schielzeth. var_fixed is the variance of the
    fixed-effect linear predictor (X @ fe_params) across observations.
    """
    if res is None:
        return {'Marginal R2': np.nan, 'Conditional R2': np.nan}
    try:
        fe_pred = (np.asarray(res.model.exog, float)
                   @ np.asarray(res.fe_params, float))
        var_f = float(np.var(fe_pred))
    except Exception:                                           # noqa: BLE001
        return {'Marginal R2': np.nan, 'Conditional R2': np.nan}
    var_re = float(np.nansum(np.atleast_1d(np.asarray(res.vcomp, float))))
    if getattr(res.model, 'k_re', 0) > 0:      # fallback path random intercept
        var_re += float(np.asarray(res.cov_re)[0, 0])
    total = var_f + var_re + float(res.scale)
    if total <= 0:
        return {'Marginal R2': np.nan, 'Conditional R2': np.nan}
    return {'Marginal R2': var_f / total,
            'Conditional R2': (var_f + var_re) / total}
