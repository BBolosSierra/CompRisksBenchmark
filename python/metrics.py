
'''
This is a copy paste from DeepHit. The reason is because we want to use their 
c-index Antolini version for competing risks.

- It requires train data to model the censoring distribution (that censoring distribution is after used to 
adjust for censoring with the G)
- It is like a naive version of Wolbers 2014 without the B. 
- It does actually not involve any cause inside of the formula, it directly uses the CIF cause of interest. 

'''

'''
This provide time-dependent Concordance index and Brier Score:
    - Use weighted_c_index and weighted_brier_score, which are the unbiased estimates.
    
See equations and descriptions eq. (11) and (12) of the following paper:
    - C. Lee, W. R. Zame, A. Alaa, M. van der Schaar, "Temporal Quilting for Survival Analysis", AISTATS 2019
'''

import numpy as np
from lifelines import KaplanMeierFitter


### C(t)-INDEX CALCULATION
def c_index(Prediction, Time_survival, Death, Time):
    '''
        This is a cause-specific c(t)-index
        - Prediction      : risk at Time (higher --> more risky)
        - Time_survival   : survival/censoring time
        - Death           :
            > 1: death
            > 0: censored (including death from other cause)
        - Time            : time of evaluation (time-horizon when evaluating C-index)
    '''
    N = len(Prediction)
    A = np.zeros((N,N))
    Q = np.zeros((N,N))
    N_t = np.zeros((N,N))
    Num = 0
    Den = 0
    for i in range(N):
        A[i, np.where(Time_survival[i] < Time_survival)] = 1
        Q[i, np.where(Prediction[i] > Prediction)] = 1
  
        if (Time_survival[i]<=Time and Death[i]==1):
            N_t[i,:] = 1

    Num  = np.sum(((A)*N_t)*Q)
    Den  = np.sum((A)*N_t)

    if Num == 0 and Den == 0:
        result = -1 # not able to compute c-index!
    else:
        result = float(Num/Den)

    return result

##### WEIGHTED C-INDEX & BRIER-SCORE
def CensoringProb(Y, T):

    T = T.reshape([-1]) # (N,) - np array
    Y = Y.reshape([-1]) # (N,) - np array

    kmf = KaplanMeierFitter()
    kmf.fit(T, event_observed=(Y==0).astype(int))  # censoring prob = survival probability of event "censoring"
    G = np.asarray(kmf.survival_function_.reset_index()).transpose()
    G[1, G[1, :] == 0] = G[1, G[1, :] != 0][-1]  #fill 0 with ZoH (to prevent nan values)
    
    return G


### C(t)-INDEX CALCULATION: this account for the weighted average for unbaised estimation
### there is a mistake in the description, as the inputs are not Time_survivial and Death. 
def weighted_c_index(T_train, Y_train, Prediction, T_test, Y_test, Time):
    '''
        This is a cause-specific c(t)-index
        - Prediction      : risk at Time (higher --> more risky)
        - Time_survival   : survival/censoring time
        - Death           :
            > 1: death
            > 0: censored (including death from other cause)
        - Time            : time of evaluation (time-horizon when evaluating C-index)
    '''
    G = CensoringProb(Y_train, T_train)

    N = len(Prediction)
    A = np.zeros((N,N))
    Q = np.zeros((N,N))
    N_t = np.zeros((N,N))
    Num = 0
    Den = 0
    for i in range(N):
        tmp_idx = np.where(G[0,:] >= T_test[i])[0]

        if len(tmp_idx) == 0:
            W = (1./G[1, -1])**2
        else:
            W = (1./G[1, tmp_idx[0]])**2
        #print("Prediction shape:", np.shape(Prediction))
        #print("Prediction ndim:", np.ndim(Prediction))
        #print("T_test shape:", np.shape(T_test))
        #print("Y_test shape:", np.shape(Y_test))
        #print("A shape:", A.shape)
        #print("Q shape:", Q.shape)
        #print("i:", i)

        A[i, np.where(T_test[i] < T_test)] = 1. * W
        Q[i, np.where(Prediction[i] > Prediction)] = 1. # give weights

        if (T_test[i]<=Time and Y_test[i]==1):
            N_t[i,:] = 1.

    Num  = np.sum(((A)*N_t)*Q)
    Den  = np.sum((A)*N_t)

    if Num == 0 and Den == 0:
        result = -1 # not able to compute c-index!
    else:
        result = float(Num/Den)

    return result


### Pycox code for Antolinis version of C-index with single risk (not competing risks)
### I believe they used this in DeSurv
### does not consider censoring adjustment as it is.
import numba
import pandas as pd

@numba.jit(nopython=True)
def _is_comparable(t_i, t_j, d_i, d_j):
    return ((t_i < t_j) & d_i) | ((t_i == t_j) & (d_i | d_j))

@numba.jit(nopython=True)
def _is_comparable_antolini(t_i, t_j, d_i, d_j):
    return ((t_i < t_j) & d_i) | ((t_i == t_j) & d_i & (d_j == 0))

@numba.jit(nopython=True)
def _is_concordant(s_i, s_j, t_i, t_j, d_i, d_j):
    conc = 0.
    if t_i < t_j:
        conc = (s_i < s_j) + (s_i == s_j) * 0.5
    elif t_i == t_j: 
        if d_i & d_j:
            conc = 1. - (s_i != s_j) * 0.5
        elif d_i:
            conc = (s_i < s_j) + (s_i == s_j) * 0.5  # different from RSF paper.
        elif d_j:
            conc = (s_i > s_j) + (s_i == s_j) * 0.5  # different from RSF paper.
    return conc * _is_comparable(t_i, t_j, d_i, d_j)

@numba.jit(nopython=True)
def _is_concordant_antolini(s_i, s_j, t_i, t_j, d_i, d_j):
    return (s_i < s_j) & _is_comparable_antolini(t_i, t_j, d_i, d_j)

@numba.jit(nopython=True, parallel=True)
def _sum_comparable(t, d, is_comparable_func):
    n = t.shape[0]
    count = 0.
    for i in numba.prange(n):
        for j in range(n):
            if j != i:
                count += is_comparable_func(t[i], t[j], d[i], d[j])
    return count

@numba.jit(nopython=True, parallel=True)
def _sum_concordant(s, t, d):
    n = len(t)
    count = 0.
    for i in numba.prange(n):
        for j in range(n):
            if j != i:
                count += _is_concordant(s[i, i], s[i, j], t[i], t[j], d[i], d[j])
    return count

@numba.jit(nopython=True, parallel=True)
def _sum_concordant_disc(s, t, d, s_idx, is_concordant_func):
    n = len(t)
    count = 0
    for i in numba.prange(n):
        idx = s_idx[i]
        for j in range(n):
            if j != i:
                count += is_concordant_func(s[idx, i], s[idx, j], t[i], t[j], d[i], d[j])
    return count

def concordance_td(durations, events, surv, surv_idx, method='adj_antolini'):
    """Time dependent concorance index from
    Antolini, L.; Boracchi, P.; and Biganzoli, E. 2005. A timedependent discrimination
    index for survival data. Statistics in Medicine 24:3927–3944.

    If 'method' is 'antolini', the concordance from Antolini et al. is computed.
    
    If 'method' is 'adj_antolini' (default) we have made a small modifications
    for ties in predictions and event times.
    We have followed step 3. in Sec 5.1. in Random Survial Forests paper, except for the last
    point with "T_i = T_j, but not both are deaths", as that doesn't make much sense.
    See '_is_concordant'.

    Arguments:
        durations {np.array[n]} -- Event times (or censoring times.)
        events {np.array[n]} -- Event indicators (0 is censoring).
        surv {np.array[n_times, n]} -- Survival function (each row is a duraratoin, and each col
            is an individual).
        surv_idx {np.array[n_test]} -- Mapping of survival_func s.t. 'surv_idx[i]' gives index in
            'surv' corresponding to the event time of individual 'i'.

    Keyword Arguments:
        method {str} -- Type of c-index 'antolini' or 'adj_antolini' (default {'adj_antolini'}).

    Returns:
        float -- Time dependent concordance index.
    """
    if np.isfortran(surv):
        surv = np.array(surv, order='C')
    assert durations.shape[0] == surv.shape[1] == surv_idx.shape[0] == events.shape[0]
    assert type(durations) is type(events) is type(surv) is type(surv_idx) is np.ndarray
    if events.dtype in ('float', 'float32'):
        events = events.astype('int32')
    if method == 'adj_antolini':
        is_concordant = _is_concordant
        is_comparable = _is_comparable
        return (_sum_concordant_disc(surv, durations, events, surv_idx, is_concordant) /
                _sum_comparable(durations, events, is_comparable))
    elif method == 'antolini':
        is_concordant = _is_concordant_antolini
        is_comparable = _is_comparable_antolini
        return (_sum_concordant_disc(surv, durations, events, surv_idx, is_concordant) /
                _sum_comparable(durations, events, is_comparable))
    return ValueError(f"Need 'method' to be e.g. 'antolini', got '{method}'.")


### VERSION 1  
## swaping the order of s_i < s_j... s_i -> cif_i, from survival to CIF. 

### adj antolini

@numba.jit(nopython=True)
def _is_comparable_1(t_i, t_j, d_i, d_j):
    return ((t_i < t_j) & d_i) | ((t_i == t_j) & (d_i | d_j))

@numba.jit(nopython=True)
def _is_concordant_1(cif_i, cif_j, t_i, t_j, d_i, d_j):
    conc = 0.
    if t_i < t_j:
        conc = (cif_i > cif_j) + (cif_i == cif_j) * 0.5
    elif t_i == t_j: 
        if d_i & d_j:
            conc = 1. - (cif_i != cif_j) * 0.5
        elif d_i:
            conc = (cif_i > cif_j) + (cif_i == cif_j) * 0.5  # different from RSF paper.
        elif d_j:
            conc = (cif_i < cif_j) + (cif_i == cif_j) * 0.5  # different from RSF paper.
    return conc * _is_comparable_1(t_i, t_j, d_i, d_j)

### antolini

@numba.jit(nopython=True)
def _is_comparable_antolini_1(t_i, t_j, d_i, d_j):
    return ((t_i < t_j) & d_i) | ((t_i == t_j) & d_i & (d_j == 0))

@numba.jit(nopython=True)
def _is_concordant_antolini_1(cif_i, cif_j, t_i, t_j, d_i, d_j):
    return (cif_i > cif_j) & _is_comparable_antolini_1(t_i, t_j, d_i, d_j)

## common to both

@numba.jit(nopython=True, parallel=True)
def _sum_comparable_1(t, d, is_comparable_func):
    n = t.shape[0]
    count = 0.
    for i in numba.prange(n):
        for j in range(n):
            if j != i:
                count += is_comparable_func(t[i], t[j], d[i], d[j])
    return count
@numba.jit(nopython=True, parallel=True)
def _sum_concordant_disc_1(cif, t, d, cif_idx, is_concordant_func):
    n = len(t)
    count = 0
    for i in numba.prange(n):
        idx = cif_idx[i]
        for j in range(n):
            if j != i:
                count += is_concordant_func(cif[idx, i], cif[idx, j], t[i], t[j], d[i], d[j])
    return count

def concordance_td_pycox(durations, events, cif, cif_idx, method = "adj_antolini", cause_of_interest=None):
    if np.isfortran(cif):
        cif = np.array(cif, order='C')

    assert durations.shape[0] == cif.shape[1] == cif_idx.shape[0] == events.shape[0]
    assert type(durations) is type(events) is type(cif) is type(cif_idx) is np.ndarray
    if events.dtype in ('float', 'float32'):
        events = events.astype('int32')

    # although we are already doing this before calling the function,
    # we make it explicit here for others to use
    # it is very important for CR settings, as we only wanna evaluate the 
    # cause of interest.
    #d = (events == cause_of_interest).astype(np.int32)
    # this is coded now inside of prior funcion

    if method == "adj_antolini":
        is_concordant = _is_concordant_1
        is_comparable = _is_comparable_1
        return (_sum_concordant_disc_1(cif, durations, events, cif_idx, is_concordant) /
                _sum_comparable_1(durations, events, is_comparable))
    # no adj
    if method == "antolini":
        is_concordant = _is_concordant_antolini_1
        is_comparable = _is_comparable_antolini_1
        return (_sum_concordant_disc_1(cif, durations, events, cif_idx, is_concordant) /
                _sum_comparable_1(durations, events, is_comparable))
