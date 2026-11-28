import numpy as np
import pandas as pd

ENGINEERED_COLS = [
    'int_rate_x_term', 'interest_burden_to_income', 'rate_fico_ratio',
    'dti_x_revol_util', 'dti_per_fico', 'log_annual_inc', 'log_loan_amnt', 'log_revol_bal',
    'credit_age_years', 'acc_velocity', 'inq_per_open_acc', 'derog_total',
    'bc_headroom_ratio', 'revol_bal_to_avg_bal', 'tot_bal_to_income', 'has_mortgage',
    'sub_grade_x_term', 'sub_grade_x_dti', 'stress_flags',
]
LAST_PYMNT_COLS = ['last_pymnt_x_rate', 'last_pymnt_shortfall', 'late_pay_flag']


def add_features(df, use_last_pymnt=True):
    d = df.copy()
    f = lambda c: d[c].astype('float64')

    d['int_rate_x_term']            = f('int_rate') * f('term_months')
    d['interest_burden_to_income']  = (f('int_rate') / 100 * f('loan_amnt') * f('term_months') / 12) / (f('annual_inc') + 1)
    d['rate_fico_ratio']            = f('int_rate') / (f('fico_score') - 600).clip(lower=1)
    d['dti_x_revol_util']           = f('dti') * f('revol_util') / 100
    d['dti_per_fico']               = f('dti') / f('fico_score').clip(lower=1)
    d['log_annual_inc']             = np.log1p(f('annual_inc').clip(lower=0))
    d['log_loan_amnt']              = np.log1p(f('loan_amnt').clip(lower=0))
    d['log_revol_bal']              = np.log1p(f('revol_bal').clip(lower=0))
    d['credit_age_years']           = f('mo_sin_old_rev_tl_op') / 12
    d['acc_velocity']               = f('acc_open_past_24mths') / (f('total_acc') + 1)
    d['inq_per_open_acc']           = f('inq_last_6mths') / (f('open_acc') + 1)
    d['derog_total']                = f('delinq_2yrs') + f('pub_rec') + f('pub_rec_bankruptcies')
    d['bc_headroom_ratio']          = f('bc_open_to_buy') / (f('total_rev_hi_lim') + 1)
    d['revol_bal_to_avg_bal']       = f('revol_bal') / (f('avg_cur_bal').abs() + 1)
    d['tot_bal_to_income']          = f('tot_cur_bal') / (f('annual_inc') + 1)
    d['has_mortgage']               = (f('mort_acc') > 0).astype('float64')
    d['sub_grade_x_term']           = f('sub_grade_num') * f('term_months')
    d['sub_grade_x_dti']            = f('sub_grade_num') * f('dti')
    d['stress_flags']               = ((f('revol_util') >= 85).astype(int) + (f('Post_Loan_DTI') >= 42).astype(int)
                                       + (f('bc_util') >= 90).astype(int) + (f('percent_bc_gt_75') >= 75).astype(int)
                                       + (f('inq_last_6mths') >= 3).astype(int)).astype('float64')
    cols = list(ENGINEERED_COLS)

    if use_last_pymnt:
        lp = f('Last_Pymnt_to_Installment')
        d['last_pymnt_x_rate']      = lp * f('int_rate')
        d['last_pymnt_shortfall']   = (1 - lp).clip(lower=0)
        d['late_pay_flag']          = (lp < 0.95).astype('float64')
        cols += LAST_PYMNT_COLS

    d[cols] = d[cols].replace([np.inf, -np.inf], np.nan).astype('float32')
    return d, cols
