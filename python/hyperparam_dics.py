### HP GRIDS

HP_GRID_MEDIUM_DESURV = [
        {"hidden_dim": 32,  "lr": 3e-4,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 32,  "lr": 1e-3,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 64,  "lr": 3e-4,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 64,  "lr": 1e-3,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 128, "lr": 3e-4,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 128, "lr": 1e-3,  "batch_size": 128, "extra": {}},   
    ]

# for GRI we do not need a big net. We are also using imputed data, a very small inner sets. 
HP_GRID_GRI_DESURV = [
# small model, conservative LR
#{"hidden_dim": 16, "lr": 1e-4, "batch_size": 128, "extra": {"dropout": 0.0, "weight_decay": 1e-4}},
#{"hidden_dim": 16, "lr": 3e-4, "batch_size": 128, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},

# medium model, still regularized
#{"hidden_dim": 32, "lr": 1e-4, "batch_size": 128, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
#{"hidden_dim": 32, "lr": 3e-4, "batch_size": 128, "extra": {"dropout": 0.2, "weight_decay": 1e-4}},
#{"hidden_dim": 32, "lr": 1e-3, "batch_size": 128, "extra": {"dropout": 0.2, "weight_decay": 1e-4}},

# higher capacity only with stronger regularization
#{"hidden_dim": 64, "lr": 1e-4, "batch_size": 128, "extra": {"dropout": 0.2, "weight_decay": 1e-4}},
#{"hidden_dim": 64, "lr": 3e-4, "batch_size": 128, "extra": {"dropout": 0.3, "weight_decay": 1e-4}},
#{"hidden_dim": 64, "lr": 3e-4, "batch_size": 256, "extra": {"dropout": 0.3, "weight_decay": 1e-4}},
{"hidden_dim": 16, "lr": 1e-4,  "batch_size": 128, "extra": {"dropout": 0.0, "weight_decay": 1e-4}},

# test if you need smaller steps (common after imputation + one-hot)
{"hidden_dim": 16, "lr": 5e-5,  "batch_size": 256, "extra": {"dropout": 0.0, "weight_decay": 1e-4}},
{"hidden_dim": 16, "lr": 1e-4,  "batch_size": 256, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
{"hidden_dim": 16, "lr": 2e-4,  "batch_size": 256, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
# probe higher regularization (imputation noise tends to want this)
{"hidden_dim": 16, "lr": 1e-4,  "batch_size": 256, "extra": {"dropout": 0.1, "weight_decay": 5e-4}},
{"hidden_dim": 16, "lr": 1e-4,  "batch_size": 256, "extra": {"dropout": 0.2, "weight_decay": 1e-3}},

# moderate capacity (your runs sometimes prefer this for cause 2)
{"hidden_dim": 32, "lr": 5e-5,  "batch_size": 256, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
{"hidden_dim": 32, "lr": 1e-4,  "batch_size": 256, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
{"hidden_dim": 32, "lr": 1e-4,  "batch_size": 256, "extra": {"dropout": 0.2, "weight_decay": 5e-4}},
{"hidden_dim": 32, "lr": 2e-4,  "batch_size": 256, "extra": {"dropout": 0.2, "weight_decay": 1e-4}},

# high capacity only under strong regularization + small LR
{"hidden_dim": 64, "lr": 5e-5,  "batch_size": 256, "extra": {"dropout": 0.2, "weight_decay": 5e-4}},
{"hidden_dim": 64, "lr": 1e-4,  "batch_size": 256, "extra": {"dropout": 0.3, "weight_decay": 1e-3}},
]   

# based on their code ...
'''HP_GRID_METABRIC_DEEPHIT = [
{"lr": 1e-4, "batch_size": 32,  "hidden_dim": 100,
    "extra": {"h_dim_shared": 100, "h_dim_CS": 100, "num_layers_shared": 2, "num_layers_CS": 2,
            "active_fn": "relu", "keep_prob": 0.6, "alpha": 1.0, "beta": 0.1, "gamma": 0.0}},
{"lr": 1e-4, "batch_size": 32,  "hidden_dim": 100,
    "extra": {"h_dim_shared": 100, "h_dim_CS": 100, "num_layers_shared": 2, "num_layers_CS": 2,
            "active_fn": "relu", "keep_prob": 0.6, "alpha": 1.0, "beta": 0.5, "gamma": 0.0}},
{"lr": 1e-4, "batch_size": 64,  "hidden_dim": 200,
    "extra": {"h_dim_shared": 200, "h_dim_CS": 200, "num_layers_shared": 2, "num_layers_CS": 2,
            "active_fn": "relu", "keep_prob": 0.6, "alpha": 1.0, "beta": 1.0, "gamma": 0.0}},
{"lr": 1e-4, "batch_size": 64,  "hidden_dim": 200,
    "extra": {"h_dim_shared": 200, "h_dim_CS": 200, "num_layers_shared": 3, "num_layers_CS": 3,
            "active_fn": "elu",  "keep_prob": 0.6, "alpha": 1.0, "beta": 1.0, "gamma": 0.0}},
{"lr": 1e-4, "batch_size": 128, "hidden_dim": 300,
    "extra": {"h_dim_shared": 300, "h_dim_CS": 300, "num_layers_shared": 3, "num_layers_CS": 3,
            "active_fn": "tanh", "keep_prob": 0.6, "alpha": 1.0, "beta": 3.0, "gamma": 0.0}},
{"lr": 1e-4, "batch_size": 128, "hidden_dim": 300,
    "extra": {"h_dim_shared": 300, "h_dim_CS": 300, "num_layers_shared": 5, "num_layers_CS": 5,
            "active_fn": "relu", "keep_prob": 0.6, "alpha": 1.0, "beta": 5.0, "gamma": 0.0}},]'''
'''
HP_GRID_METABRIC_DEEPHIT = [
{"hidden_dim": 64,  "lr": 1e-3, "batch_size": 128, "extra": {"dropout": 0.1, "alpha": 0.2, "sigma": 0.1}},
{"hidden_dim": 64,  "lr": 3e-4, "batch_size": 128, "extra": {"dropout": 0.1, "alpha": 0.2, "sigma": 0.1}},
{"hidden_dim": 128, "lr": 1e-3, "batch_size": 256, "extra": {"dropout": 0.2, "alpha": 0.2, "sigma": 0.1}},
{"hidden_dim": 128, "lr": 3e-4, "batch_size": 256, "extra": {"dropout": 0.2, "alpha": 0.2, "sigma": 0.1}},]'''


HP_GRID_METABRIC_DEEPHIT = [
{
    "hidden_dim": 128, "lr": 1e-3, "batch_size": 256,
    "extra": {
        "optimizer": "adam",
        "weight_decay": 1e-4,
        "dropout": 0.2,
        "alpha": 0.2, "sigma": 0.1,
    }
},
{
    "hidden_dim": 128, "lr": 1e-2, "batch_size": 256,
    "extra": {
        "optimizer": "adamwr",
        "decoupled_weight_decay": 1e-2,
        "cycle_len": 1,
        "cycle_multiplier": 2,
        "cycle_eta_multiplier": 0.8,
        "dropout": 0.2,
        "alpha": 0.2, "sigma": 0.1,
    }
}]

HP_GRID_DEEPHIT = [
# Adam
{"hidden_dim": 32, "lr": 3e-4, "batch_size": 128,
    "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.1,
            "optimizer": "adam", "weight_decay": 1e-4,
            "alpha": 0.2, "sigma": 0.1}},
{"hidden_dim": 32, "lr": 1e-3, "batch_size": 128,
    "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.1,
            "optimizer": "adam", "weight_decay": 1e-4,
            "alpha": 0.2, "sigma": 0.1}},

{"hidden_dim": 64, "lr": 3e-4, "batch_size": 128,
    "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.2,
            "optimizer": "adam", "weight_decay": 5e-4,
            "alpha": 0.2, "sigma": 0.1}},
{"hidden_dim": 64, "lr": 1e-3, "batch_size": 128,
    "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.2,
            "optimizer": "adam", "weight_decay": 5e-4,
            "alpha": 0.2, "sigma": 0.1}},

{"hidden_dim": 64, "lr": 1e-4, "batch_size": 256,
    "extra": {"num_layers": 3, "batch_norm": True, "dropout": 0.3,
            "optimizer": "adam", "weight_decay": 1e-3,
            "alpha": 0.2, "sigma": 0.1}},
{"hidden_dim": 128, "lr": 3e-4, "batch_size": 256,
    "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.3,
            "optimizer": "adam", "weight_decay": 1e-3,
            "alpha": 0.2, "sigma": 0.1}},

# AdamWR 
{"hidden_dim": 32, "lr": 1e-2, "batch_size": 128,
    "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.2,
            "optimizer": "adamwr",
            "decoupled_weight_decay": 1e-2,
            "cycle_len": 1, "cycle_multiplier": 2, "cycle_eta_multiplier": 0.8,
            "alpha": 0.2, "sigma": 0.1}},
{"hidden_dim": 64, "lr": 1e-2, "batch_size": 128,
    "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.3,
            "optimizer": "adamwr",
            "decoupled_weight_decay": 1e-2,
            "cycle_len": 1, "cycle_multiplier": 2, "cycle_eta_multiplier": 0.8,
            "alpha": 0.2, "sigma": 0.1}},

{"hidden_dim": 32, "lr": 5e-3, "batch_size": 256,
    "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.2,
            "optimizer": "adamwr",
            "decoupled_weight_decay": 5e-3,
            "cycle_len": 1, "cycle_multiplier": 2, "cycle_eta_multiplier": 0.8,
            "alpha": 0.2, "sigma": 0.1}},
{"hidden_dim": 64, "lr": 5e-3, "batch_size": 256,
    "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.3,
            "optimizer": "adamwr",
            "decoupled_weight_decay": 5e-3,
            "cycle_len": 1, "cycle_multiplier": 2, "cycle_eta_multiplier": 0.8,
            "alpha": 0.2, "sigma": 0.1}},

# rank loss temperature
{"hidden_dim": 64, "lr": 3e-4, "batch_size": 128,
    "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.2,
            "optimizer": "adam", "weight_decay": 5e-4,
            "alpha": 0.2, "sigma": 0.05}},
{"hidden_dim": 64, "lr": 3e-4, "batch_size": 128,
    "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.2,
            "optimizer": "adam", "weight_decay": 5e-4,
            "alpha": 0.2, "sigma": 0.2}},

# for like metabric this might be useful
{"hidden_dim": 128, "lr": 1e-3, "batch_size": 256,
    "extra": {"num_layers": 2, "batch_norm": True,
            "optimizer": "adam", "weight_decay": 1e-4,
            "dropout": 0.2, "alpha": 0.2, "sigma": 0.1}},
{"hidden_dim": 128, "lr": 1e-2, "batch_size": 256,
    "extra": {"num_layers": 2, "batch_norm": True,
            "optimizer": "adamwr",
            "decoupled_weight_decay": 1e-2,
            "cycle_len": 1, "cycle_multiplier": 2, "cycle_eta_multiplier": 0.8,
            "dropout": 0.2, "alpha": 0.2, "sigma": 0.1}},
]

HP_GRID_GRI_DEEPHIT = [
# tiny nets (good default for small folds)
{"hidden_dim": 16, "lr": 3e-4, "batch_size": 64,
    "extra": {"num_layers": 1, "batch_norm": False, "dropout": 0.1,
            "optimizer": "adam", "weight_decay": 1e-4,
            "alpha": 0.2, "sigma": 0.1}},
{"hidden_dim": 16, "lr": 1e-3, "batch_size": 64,
    "extra": {"num_layers": 1, "batch_norm": False, "dropout": 0.2,
            "optimizer": "adam", "weight_decay": 5e-4,
            "alpha": 0.2, "sigma": 0.1}},

# small nets, 2 layers
{"hidden_dim": 32, "lr": 3e-4, "batch_size": 64,
    "extra": {"num_layers": 2, "batch_norm": False, "dropout": 0.1,
            "optimizer": "adam", "weight_decay": 1e-4,
            "alpha": 0.2, "sigma": 0.1}},
{"hidden_dim": 32, "lr": 1e-3, "batch_size": 64,
    "extra": {"num_layers": 2, "batch_norm": False, "dropout": 0.2,
            "optimizer": "adam", "weight_decay": 5e-4,
            "alpha": 0.2, "sigma": 0.1}},
{"hidden_dim": 32, "lr": 1e-4, "batch_size": 128,
    "extra": {"num_layers": 2, "batch_norm": False, "dropout": 0.3,
            "optimizer": "adam", "weight_decay": 1e-3,
            "alpha": 0.2, "sigma": 0.1}},

# moderate nets (only if small nets underfit)
{"hidden_dim": 64, "lr": 3e-4, "batch_size": 64,
    "extra": {"num_layers": 2, "batch_norm": False, "dropout": 0.2,
            "optimizer": "adam", "weight_decay": 5e-4,
            "alpha": 0.2, "sigma": 0.1}},
{"hidden_dim": 64, "lr": 1e-4, "batch_size": 128,
    "extra": {"num_layers": 2, "batch_norm": False, "dropout": 0.3,
            "optimizer": "adam", "weight_decay": 1e-3,
            "alpha": 0.2, "sigma": 0.1}},
{"hidden_dim": 64, "lr": 3e-4, "batch_size": 128,
    "extra": {"num_layers": 3, "batch_norm": False, "dropout": 0.3,
            "optimizer": "adam", "weight_decay": 1e-3,
            "alpha": 0.2, "sigma": 0.1}},

# calibration-leaning variants (more NLL, less ranking)
{"hidden_dim": 32, "lr": 3e-4, "batch_size": 64,
    "extra": {"num_layers": 2, "batch_norm": False, "dropout": 0.2,
            "optimizer": "adam", "weight_decay": 5e-4,
            "alpha": 0.5, "sigma": 0.1}},
{"hidden_dim": 32, "lr": 3e-4, "batch_size": 64,
    "extra": {"num_layers": 2, "batch_norm": False, "dropout": 0.2,
            "optimizer": "adam", "weight_decay": 5e-4,
            "alpha": 0.8, "sigma": 0.1}},
]   



#HP_GRID = HP_GRID_METABRIC if args.dataset == "METABRIC" else HP_GRID_GRI