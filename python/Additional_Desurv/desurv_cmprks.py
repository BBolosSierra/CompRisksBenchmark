# How to train Desurv WITH COMPETING RISKS
# Adapted version from desurv.py (authors) to account for competing risks

import numpy as np
import pandas as pd
import torch
import h5py
from pathlib import Path
import matplotlib.pyplot as plt


#from pycox.datasets import support
from pycox.evaluation import EvalSurv
from sklearn.preprocessing import StandardScaler
from sklearn_pandas import DataFrameMapper
from torch.utils.data import TensorDataset, DataLoader

from classes import ODESurvMultiple 

np.random.seed(42)
torch.manual_seed(42)

df_train = pd.read_csv('/Users/s2595589/WORK/DeSurv/DeSurv/synthetic_deephit_comprisk.csv')
df_train = df_train.drop(columns=['true_time', 'true_label'])
df_train = df_train.sample(n=780)

df_test = df_train.sample(frac=0.2)
df_train = df_train.drop(df_test.index)
df_val = df_train.sample(frac=0.2)
df_train = df_train.drop(df_val.index)

cols_standardize = ['feature1', 'feature2',
       'feature3', 'feature4', 'feature5', 'feature6', 'feature7', 'feature8',
       'feature9', 'feature10', 'feature11', 'feature12']

standardize = [([col], StandardScaler()) for col in cols_standardize]

x_mapper = DataFrameMapper(standardize)


x_train = x_mapper.fit_transform(df_train).astype('float32')
x_val = x_mapper.transform(df_val).astype('float32')
x_test = x_mapper.transform(df_test).astype('float32')

get_target = lambda df: (df['time'].values, df['label'].values)
y_train = get_target(df_train)
y_val = get_target(df_val)
y_test = get_target(df_test)

t_train, e_train = y_train
t_val, e_val = y_val
t_test, e_test = y_test

t_train_max = np.amax(t_train)
t_train = t_train / t_train_max
t_val = t_val / t_train_max
t_test = t_test / t_train_max

batch_size = 32

dataset_train = TensorDataset(*[torch.tensor(u,dtype=dtype_) for u, dtype_ in [(x_train,torch.float32),
                                                                               (t_train,torch.float32),
                                                                               (e_train,torch.long)]])
data_loader_train = DataLoader(dataset_train, batch_size=batch_size, pin_memory=True, shuffle=False, drop_last=True)

dataset_val = TensorDataset(*[torch.tensor(u,dtype=dtype_) for u, dtype_ in [(x_val,torch.float32),
                                                                               (t_val,torch.float32),
                                                                               (e_val,torch.long)]])
data_loader_val = DataLoader(dataset_val, batch_size=batch_size, pin_memory=True, shuffle=False)

dataset_test = TensorDataset(*[torch.tensor(u,dtype=dtype_) for u, dtype_ in [(x_test,torch.float32),
                                                                               (t_test,torch.float32),
                                                                               (e_test,torch.long)]])
data_loader_test = DataLoader(dataset_test, batch_size=batch_size, pin_memory=True, shuffle=False)

hidden_dim = 32
training = True 

lr = 1e-3

xdim = x_train.shape[1]

model = ODESurvMultiple(lr, xdim, hidden_dim, num_risks=len(np.unique(df_train['label']))-1)

ckpt = Path("/Users/s2595589/WORK/Benchmark/python/Additional_Desurv/testing_desurv.pt")
ckpt.parent.mkdir(parents=True, exist_ok=True)

if training:
    model.optimize(data_loader_train, n_epochs=300, logging_freq=1, data_loader_val=data_loader_val, max_wait=20)
    torch.save(model.state_dict(), ckpt)
    model.eval()
else:
    state_dict = torch.load(ckpt)
    model.load_state_dict(state_dict)
    model.eval()

argsortttest = np.argsort(t_test)
t_test = t_test[argsortttest]
e_test = e_test[argsortttest]
x_test = x_test[argsortttest,:]

n_eval = 20
t_eval = np.linspace(0,np.amax(t_test),n_eval)


#### modfiy 
with torch.no_grad():
    #t_ = torch.tensor(np.concatenate([t_eval]*x_test.shape[0], 0),dtype=torch.float32)
    #x_ = torch.tensor(np.repeat(x_test, [t_eval.size]*x_test.shape[0], axis=0), dtype=torch.float32)
    #surv_preds, pi = model.predict(x_,t_)

    N = x_test.shape[0]
    T = t_eval.shape[0]

    # repeat each x_test row T times
    x_ = np.repeat(x_test, repeats=T, axis=0)          # (N*T, cov_dim)
    # tile t_eval for all individuals
    t_ = np.tile(t_eval, N)                            # (N*T,)

    # convert to tensors on same device
    x_ = torch.tensor(x_, dtype=torch.float32, device=model.odenet.device)
    t_ = torch.tensor(t_, dtype=torch.float32, device=model.odenet.device)

    surv_preds, pi = model.predict(x_, t_)             # shapes (N*T, K) each

    K = surv_preds.shape[1]

    cif = surv_preds.view(N, T, K).detach().cpu().numpy()

    rng = np.random.default_rng(0)
    idx = rng.choice(N, size=5, replace=False)

    # plot
    fig, axes = plt.subplots(5, 1, figsize=(7, 10), sharex=True)
    for ax, i in zip(axes, idx):
        for k in range(K):
            ax.plot(t_eval, cif[i, :, k], label=f"risk {k+1}")
        ax.set_title(f"patient {i}")
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("time")
    axes[0].set_ylabel("CIF")
    plt.tight_layout()
    plt.show()


# evaluation should be modified adjusting for competing risks
# to the best of our knowledge there is not resources in 
# python that adjust for censoring and competing risks at the same 
# time, they are often for single risk cases...
# we perform the evaluation in R, to compare all models based on 
# the same metrics

'''
ev = EvalSurv(surv, t_test, e_test, censor_surv='km')

time_grid = np.linspace(t_test.min(), 0.9*t_test.max(), 1000)
print(ev.concordance_td())
print(ev.integrated_brier_score(time_grid))
print(ev.integrated_nbll(time_grid))'''
