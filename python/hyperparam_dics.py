### HP GRIDS
HP_GRID_DEFAULT_DESURV = [
    {"hidden_dim": 32,  "lr": 3e-4,  "batch_size": 32,  "extra": {}},
    {"hidden_dim": 32,  "lr": 1e-3,  "batch_size": 32,  "extra": {}},
    {"hidden_dim": 64,  "lr": 3e-4,  "batch_size": 32,  "extra": {}},
    {"hidden_dim": 64,  "lr": 1e-3,  "batch_size": 32,  "extra": {}},
    {"hidden_dim": 128, "lr": 3e-4,  "batch_size": 32,  "extra": {}},
    {"hidden_dim": 128, "lr": 1e-3,  "batch_size": 32,  "extra": {}},
    # adding dropouts and weight decay
    {"hidden_dim": 16,  "lr": 1e-4,  "batch_size": 32,  "extra": {"dropout": 0.0, "weight_decay": 1e-4}},
    # smaller steps
    {"hidden_dim": 16,  "lr": 5e-5,  "batch_size": 128, "extra": {"dropout": 0.0, "weight_decay": 1e-4}},
    {"hidden_dim": 16,  "lr": 1e-4,  "batch_size": 128, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
    {"hidden_dim": 16,  "lr": 2e-4,  "batch_size": 128, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
    # probe 
    {"hidden_dim": 16,  "lr": 1e-4,  "batch_size": 128, "extra": {"dropout": 0.1, "weight_decay": 5e-4}},
    {"hidden_dim": 16,  "lr": 1e-4,  "batch_size": 128, "extra": {"dropout": 0.2, "weight_decay": 1e-3}},
    # moderate capacity
    {"hidden_dim": 32,  "lr": 5e-5,  "batch_size": 128, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
    {"hidden_dim": 32,  "lr": 1e-4,  "batch_size": 128, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
    {"hidden_dim": 32,  "lr": 1e-4,  "batch_size": 128, "extra": {"dropout": 0.2, "weight_decay": 5e-4}},
    {"hidden_dim": 32,  "lr": 2e-4,  "batch_size": 128, "extra": {"dropout": 0.2, "weight_decay": 1e-4}},
    # high capacity 
    {"hidden_dim": 64,  "lr": 5e-5,  "batch_size": 128, "extra": {"dropout": 0.2, "weight_decay": 5e-4}},
    {"hidden_dim": 64,  "lr": 1e-4,  "batch_size": 128, "extra": {"dropout": 0.3, "weight_decay": 1e-3}},
]



HP_GRID_DEFAULT_DEEPHIT = [
    # Adam conservative 
    {
        "hidden_dim": 32, "lr": 3e-4, "batch_size": 128,
        "extra": {
            "num_layers_shared": 2, "num_layers_indiv": 1,
            "batch_norm": True, "dropout": 0.1,
            "optimizer": "adam", "weight_decay": 1e-4,
            "alpha": 0.1, "sigma": 0.1
        }
    },
    {
        "hidden_dim": 32, "lr": 1e-3, "batch_size": 128,
        "extra": {
            "num_layers_shared": 2, "num_layers_indiv": 1,
            "batch_norm": True, "dropout": 0.1,
            "optimizer": "adam", "weight_decay": 1e-4,
            "alpha": 0.3, "sigma": 0.1
        }
    },

    # Adam medium capacity
    {
        "hidden_dim": 64, "lr": 3e-4, "batch_size": 128,
        "extra": {
            "num_layers_shared": 2, "num_layers_indiv": 1,
            "batch_norm": True, "dropout": 0.2,
            "optimizer": "adam", "weight_decay": 5e-4,
            "alpha": 0.5, "sigma": 0.1
        }
    },
    {
        "hidden_dim": 64, "lr": 1e-3, "batch_size": 128,
        "extra": {
            "num_layers_shared": 2, "num_layers_indiv": 1,
            "batch_norm": True, "dropout": 0.2,
            "optimizer": "adam", "weight_decay": 5e-4,
            "alpha": 0.7, "sigma": 0.1
        }
    },

    # Adam more regularized
    {
        "hidden_dim": 64, "lr": 1e-4, "batch_size": 128,
        "extra": {
            "num_layers_shared": 3, "num_layers_indiv": 1,
            "batch_norm": True, "dropout": 0.3,
            "optimizer": "adam", "weight_decay": 1e-3,
            "alpha": 0.3, "sigma": 0.1
        }
    },
    {
        "hidden_dim": 32, "lr": 3e-4, "batch_size": 128,
        "extra": {
            "num_layers_shared": 2, "num_layers_indiv": 1,
            "batch_norm": True, "dropout": 0.3,
            "optimizer": "adam", "weight_decay": 1e-3,
            "alpha": 0.7, "sigma": 0.1
        }
    },

    # Sigma search 
    {
        "hidden_dim": 64, "lr": 3e-4, "batch_size": 128,
        "extra": {
            "num_layers_shared": 2, "num_layers_indiv": 1,
            "batch_norm": True, "dropout": 0.2,
            "optimizer": "adam", "weight_decay": 5e-4,
            "alpha": 0.5, "sigma": 0.05
        }
    },
    {
        "hidden_dim": 64, "lr": 3e-4, "batch_size": 128,
        "extra": {
            "num_layers_shared": 2, "num_layers_indiv": 1,
            "batch_norm": True, "dropout": 0.2,
            "optimizer": "adam", "weight_decay": 5e-4,
            "alpha": 0.5, "sigma": 0.2
        }
    },

    # Small width 
    {
        "hidden_dim": 32, "lr": 1e-3, "batch_size": 128,
        "extra": {
            "num_layers_shared": 2, "num_layers_indiv": 1,
            "batch_norm": True, "dropout": 0.2,
            "optimizer": "adam", "weight_decay": 1e-4,
            "alpha": 0.9, "sigma": 0.1
        }
    }, 
    {
        "hidden_dim": 54,
        "lr": 1e-2,
        "batch_size": 32,
        "extra": {
            "num_layers_shared": 2,
            "num_layers_indiv": 1,
            "hidden_dim_indiv": 32,
            "batch_norm": True,
            "dropout": 0.1,
            "optimizer": "adamwr",
            "decoupled_weight_decay": 1e-2,
            "cycle_len": 1,
            "cycle_multiplier": 2,
            "cycle_eta_multiplier": 0.8,
            "alpha": 0.2,
            "sigma": 0.1
        }
    }
]

# for GRI we do not need a big net. We are also using imputed data, a very small inner sets. 
HP_GRID_GRI_DESURV = [
# small mode
#{"hidden_dim": 16, "lr": 1e-4, "batch_size": 128, "extra": {"dropout": 0.0, "weight_decay": 1e-4}},
#{"hidden_dim": 16, "lr": 3e-4, "batch_size": 128, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},

# medium mode
#{"hidden_dim": 32, "lr": 1e-4, "batch_size": 128, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
#{"hidden_dim": 32, "lr": 3e-4, "batch_size": 128, "extra": {"dropout": 0.2, "weight_decay": 1e-4}},
#{"hidden_dim": 32, "lr": 1e-3, "batch_size": 128, "extra": {"dropout": 0.2, "weight_decay": 1e-4}},

# higher capacity
#{"hidden_dim": 64, "lr": 1e-4, "batch_size": 128, "extra": {"dropout": 0.2, "weight_decay": 1e-4}},
#{"hidden_dim": 64, "lr": 3e-4, "batch_size": 128, "extra": {"dropout": 0.3, "weight_decay": 1e-4}},
#{"hidden_dim": 64, "lr": 3e-4, "batch_size": 256, "extra": {"dropout": 0.3, "weight_decay": 1e-4}},
{"hidden_dim": 16, "lr": 1e-4,  "batch_size": 128, "extra": {"dropout": 0.0, "weight_decay": 1e-4}},

# smaller steps
{"hidden_dim": 16, "lr": 5e-5,  "batch_size": 256, "extra": {"dropout": 0.0, "weight_decay": 1e-4}},
{"hidden_dim": 16, "lr": 1e-4,  "batch_size": 256, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
{"hidden_dim": 16, "lr": 2e-4,  "batch_size": 256, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
# probe higher regularization
{"hidden_dim": 16, "lr": 1e-4,  "batch_size": 256, "extra": {"dropout": 0.1, "weight_decay": 5e-4}},
{"hidden_dim": 16, "lr": 1e-4,  "batch_size": 256, "extra": {"dropout": 0.2, "weight_decay": 1e-3}},

# moderate 
{"hidden_dim": 32, "lr": 5e-5,  "batch_size": 256, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
{"hidden_dim": 32, "lr": 1e-4,  "batch_size": 256, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
{"hidden_dim": 32, "lr": 1e-4,  "batch_size": 256, "extra": {"dropout": 0.2, "weight_decay": 5e-4}},
{"hidden_dim": 32, "lr": 2e-4,  "batch_size": 256, "extra": {"dropout": 0.2, "weight_decay": 1e-4}},

# high capacity 
{"hidden_dim": 64, "lr": 5e-5,  "batch_size": 256, "extra": {"dropout": 0.2, "weight_decay": 5e-4}},
{"hidden_dim": 64, "lr": 1e-4,  "batch_size": 256, "extra": {"dropout": 0.3, "weight_decay": 1e-3}},
]   


HP_GRID_GRI_DEEPHIT = [
# tiny nets
{"hidden_dim": 16, "lr": 3e-4, "batch_size": 64,
    "extra": {"num_layers": 1, "batch_norm": False, "dropout": 0.1,
            "optimizer": "adam", "weight_decay": 1e-4,
            "alpha": 0.2, "sigma": 0.1}},
{"hidden_dim": 16, "lr": 1e-3, "batch_size": 64,
    "extra": {"num_layers": 1, "batch_norm": False, "dropout": 0.2,
            "optimizer": "adam", "weight_decay": 5e-4,
            "alpha": 0.2, "sigma": 0.1}},

# small net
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

# moderate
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

# calib
{"hidden_dim": 32, "lr": 3e-4, "batch_size": 64,
    "extra": {"num_layers": 2, "batch_norm": False, "dropout": 0.2,
            "optimizer": "adam", "weight_decay": 5e-4,
            "alpha": 0.5, "sigma": 0.1}},
{"hidden_dim": 32, "lr": 3e-4, "batch_size": 64,
    "extra": {"num_layers": 2, "batch_norm": False, "dropout": 0.2,
            "optimizer": "adam", "weight_decay": 5e-4,
            "alpha": 0.8, "sigma": 0.1}},
]   
