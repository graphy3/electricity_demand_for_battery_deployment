import os

import pandas as pd
import numpy as np
import datetime as dt
import cdsapi
from cdsapi.api import read_config
import pymc as pm
import arviz as az
from pymc.pytensorf import floatX
import pytensor.tensor as pt
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import math
import json
import cvxpy as cp

#~~~~~~~~~~~~~~~~~~~~~~~~~~DATA LOADING~~~~~~~~~~~~~~~~~~~~~~~~~~#

# make client
def make_client(rc_path):
    cfg = read_config(os.path.expanduser(rc_path))
    return cdsapi.Client(url=cfg["url"], key=cfg["key"])

# s2s api request
def s2s_request(client, params, aoi, date):
    date_str = dt.datetime.strftime(date, "%Y-%m-%d")
    year = dt.datetime.strftime(date, "%Y")
    month = dt.datetime.strftime(date, "%m")
    day = dt.datetime.strftime(date, "%d")

    dataset_s2s = "s2s-forecasts"
    request_s2s = {
        "origin": params["origin"],
        "year": year,
        "month": month,
        "day": day,
        "time": params["time"],
        "level_type": params["level_type"],
        "variable": params["variable"],
        "forecast_type": params["forecast_type"],
        "leadtime_hour": params["leadtime_hour"],
        "data_format": params["data_format"],
        "area": [aoi["lat_max"], aoi["lon_min"], aoi["lat_min"], aoi["lon_max"]]
    }

    client.retrieve(dataset_s2s, request_s2s, "data/s2s/s2s-forecasts_ohio_{ds}.grib".format(ds=date_str));

# era5 api request
def era5_request(client, params, aoi, date):
    date_str = dt.datetime.strftime(date, "%Y-%m-%d")
    year = dt.datetime.strftime(date, "%Y")
    month = dt.datetime.strftime(date, "%m")
    day = dt.datetime.strftime(date, "%d")

    dataset_era5 = "derived-era5-single-levels-daily-statistics"
    request_era5 = {
        "product_type": params["product_type"],
        "variable": params["variable"],
        "year": year,
        "month": month,
        "day": day,
        "daily_statistic": params["daily_statistic"],
        "time_zone": params["time_zone"],
        "frequency": params["frequency"],
        "area": [aoi["lat_max"], aoi["lon_min"], aoi["lat_min"], aoi["lon_max"]]
    }

    client.retrieve(dataset_era5, request_era5, "data/era5/era5_ohio_{ds}.nc".format(ds=date_str));

#~~~~~~~~~~~~~~~~~~~~~~~~~~HIERARCHICAL MODELING~~~~~~~~~~~~~~~~~~~~~~~~~~#
RANDOM_SEED = 42

# linear
def construct_hierarchical_linear(gdf):
    # groups
    grid_cell, coords = gdf.grid_cell_ID.factorize()
    coords = {"grid_cell": coords}
    # label
    demand = gdf.demand_max_date_forecast_MW
    # features
    # s2s_temp = gdf.t2m_s2s
    era5_temp = gdf.t2m_era5_date_forecast
    demand_hist = gdf.demand_max_date_MW
    # dayofweek = gdf.dayofweek_forecast

    with pm.Model(coords=coords) as varying_intercept_slope:
        grid_cell_idx = pm.Data("grid_cell_idx", grid_cell, dims="obs_id")
        # s2s_temp_idx = pm.Data("s2s_temp_idx", s2s_temp, dims="obs_id")
        era5_temp_idx = pm.Data("era5_temp_idx", era5_temp, dims="obs_id")
        # dayofweek_idx = pm.Data("dayofyear_idx", dayofweek, dims="obs_id")
        demand_hist_idx = pm.Data("demand_hist_idx", demand_hist, dims="obs_id")

        # Priors
        mu_a = pm.Normal("mu_a", mu=0.0, sigma=10.0)
        sigma_a = pm.Exponential("sigma_a", 1)

        mu_b = pm.Normal("mu_b", mu=0.0, sigma=10.0)
        sigma_b = pm.Exponential("sigma_b", 1)

        # Random intercepts
        alpha = pm.Normal("alpha", mu=mu_a, sigma=sigma_a, dims="grid_cell")
        # Random slopes
        beta_1 = pm.Normal("beta_1", mu=mu_b, sigma=sigma_b, dims="grid_cell")
        # beta_2 = pm.Normal("beta_2", mu=mu_b, sigma=sigma_b, dims="grid_cell")
        # beta_3 = pm.Normal("beta_3", mu=mu_b, sigma=sigma_b, dims="grid_cell")
        # beta_4 = pm.Normal("beta_4", mu=mu_b, sigma=sigma_b, dims="grid_cell")


        # Model error
        sigma_y = pm.Exponential("sigma_y", 1)

        # Expected value
        y_hat = alpha[grid_cell_idx] \
            + beta_1[grid_cell_idx] * era5_temp_idx \
            # + beta_2[grid_cell_idx] * demand_hist_idx

        # Data likelihood
        y_like = pm.Normal("y_like", mu=y_hat, sigma=sigma_y, observed=demand, dims="obs_id")
        return varying_intercept_slope

# eval NN
def fit_and_eval_bnn(X_train, X_test, Y_train, Y_test, bnn_func, bnn_kwargs=None, sample_kwargs=None):
    """Utility function to create a BNN from a function, sample from it, and create predictions."""
    if bnn_kwargs is None:
        bnn_kwargs = {}

    if sample_kwargs is None:
        sample_kwargs = {'chains': 1, 'progressbar': False}
    sample_kwargs.setdefault('random_seed', RANDOM_SEED)

    model = bnn_func(X_train, Y_train, **bnn_kwargs)

    with model:
        # fit model
        trace = pm.sample(**sample_kwargs)

        # thin the posterior to ~500 draws for posterior predictive sampling
        # (pm.sample_posterior_predictive has no `samples` kwarg anymore)
        thin = max(trace.posterior.sizes['draw'] // 500, 1)
        posterior_thinned = trace.posterior.sel(draw=slice(None, None, thin))

        def sample_ppc_out():
            ppc = pm.sample_posterior_predictive(posterior_thinned,
                                                 progressbar=False,
                                                 random_seed=RANDOM_SEED)
            out = az.extract(ppc, group='posterior_predictive', var_names='out').values
            # move the sample dimension to the front, like pm.sample_ppc returned it
            return np.moveaxis(out, -1, 0)

        # sample posterior predictive on the training data
        ppc_train = sample_ppc_out()

        # conditional expectation of response
        pred_train = ppc_train.mean(axis=0)

        # Make predictions on test-set
        pm.set_data({'ann_input': X_test, 'ann_output': Y_test})
        pred_test = sample_ppc_out().mean(axis=0)

        # Evaluate conditional model over grid
        # pm.set_data({'ann_input': grid, 'ann_output': dummy_out})
        # ppc_grid = sample_ppc_out()

    return pred_train, pred_test, trace #ppc_grid,


# hierarchical NN
def construct_hierarchical_nn(Xs, Ys, K, tau):
    n_grps = Xs.shape[0]
    p = Xs.shape[2]
    # Initialize random weights between each layer
    init_1 = floatX(np.random.randn(p, K))
    init_2 = floatX(np.random.randn(K, K))
    init_out = floatX(np.random.randn(K))

    with pm.Model() as neural_network:
        # Data containers so that we can swap in test data / the grid later
        Xs = pm.Data('ann_input', Xs)
        Ys = pm.Data('ann_output', Ys)

        # Group mean distribution for input to hidden layer
        weights_in_1_grp = pm.Normal('w_in_1_grp', 0, sigma=1,
                                 shape=(p, K),
                                 initval=init_1)
        # Group standard-deviation
        weights_in_1_grp_sd = pm.Gamma('w_in_1_grp_sd', tau, 1)

        # Group mean distribution for weights from 1st to 2nd layer
        weights_1_2_grp = pm.Normal('w_1_2_grp', 0, sigma=1,
                                shape=(K,K),
                                initval=init_2)
        weights_1_2_grp_sd = pm.Gamma('w_1_2_grp_sd', tau, 1)

        # Group mean distribution from hidden layer to output
        weights_2_out_grp = pm.Normal('w_2_out_grp', 0, sigma=1,
                                  shape=(K,),
                                  initval=init_out)
        weights_2_out_grp_sd = pm.Gamma('w_2_out_grp_sd', tau, 1)

        # Separate weights for each different model, just add a 3rd dimension
        # of weights
        weights_in_1_raw = pm.Normal('w_in_1',
                                     shape=(n_grps, p, K))
        # Non-centered specification of hierarchical model
        # see https://twiecki.github.io/blog/2017/02/08/bayesian-hierchical-non-centered/
        weights_in_1 = weights_in_1_raw * weights_in_1_grp_sd + weights_in_1_grp

        weights_1_2_raw = pm.Normal('w_1_2',
                                    shape=(n_grps, K, K))
        weights_1_2 = weights_1_2_raw * weights_1_2_grp_sd + weights_1_2_grp

        weights_2_out_raw = pm.Normal('w_2_out',
                                      shape=(n_grps, K))

        weights_2_out = weights_2_out_raw * weights_2_out_grp_sd + weights_2_out_grp

        # Build neural-network using relu activation function
        # pt.matmul broadcasts the matrix product over the leading (category) axis
        act_1 = pm.math.maximum(pt.matmul(Xs, weights_in_1), 0)
        act_2 = pm.math.maximum(pt.matmul(act_1, weights_1_2), 0)
        act_out = pt.matmul(act_2, weights_2_out[:, :, None])[:, :, 0]

        # Demand in each grid cell has more or less normal distribution
        out = pm.Normal('out', mu=act_out, sigma=1, observed=Ys,
                           shape=act_out.shape)

    return neural_network


def run_hnn(gdf, features, params, label, n_cells):
    n_features = len(features)
    

    Xs, Ys = [], []
    Ys_mean = []
    Ys_stdv = []
    Ys_original = []
    for id in range(n_cells):
        X = gdf.loc[gdf["grid_cell_ID"] == id, features]
        Y = gdf.loc[gdf["grid_cell_ID"] == id][label]
        X_norm = (X-X.mean())/X.std()
        Y_norm = (Y-Y.mean())/Y.std()
        Xs.append(X_norm)
        Ys.append(Y_norm)
        Ys_mean.append(Y.mean())
        Ys_stdv.append(Y.std())
        Ys_original.append(np.array(Y))
    
    Xs = np.stack(Xs)
    Ys = np.stack(Ys)
    Ys_original = np.stack(Ys_original)

    n = len(Y)
    n_train = n // 2

    Xs_train = Xs[:, :n_train, :]
    Xs_test = Xs[:, n_train:, :]
    Ys_train = Ys[:, :n_train]
    Ys_test = Ys[:, n_train:]
    Ys_original_train = Ys_original[:, :n_train]
    Ys_original_test = Ys_original[:, n_train:]

    bnn_kwargs = params
    sample_kwargs = dict(init='advi+adapt_diag', tune=1000, chains=1,
                     target_accept=0.9, progressbar=False)

    Ys_hierarchical_pred_train, Ys_hierarchical_pred_test, trace_hier = \
        fit_and_eval_bnn(
            Xs_train, Xs_test,
            Ys_train, Ys_test,
            construct_hierarchical_nn,
            bnn_kwargs=bnn_kwargs,
            sample_kwargs=sample_kwargs)
    
    return Ys_hierarchical_pred_train, Ys_hierarchical_pred_test, trace_hier, Ys_original_test, Ys_mean, Ys_stdv


def prediction_metrics(y_true, y_pred, n_cells):
    return {
        "MAE": np.mean([float(mean_absolute_error(y_true[i,:], y_pred[i,:])) for i in range(n_cells)]),
        "RMSE": np.mean([float(math.sqrt(mean_squared_error(y_true[i,:], y_pred[i,:]))) for i in range(n_cells)]),
        "MAPE_%": np.mean([float(np.mean(np.abs((y_true[i,:] - y_pred[i,:]) / np.maximum(np.abs(y_true[i,:]), 1e-6))) * 100) for i in range(n_cells)]),
        "R2": np.mean([float(r2_score(y_true[i,:], y_pred[i,:])) for i in range(n_cells)])
    }


def tune_hnn(gdf, candidate_feature_sets, candidate_params, label, tuning_metric):
    rows = []
    n_cells = gdf.grid_cell_ID.nunique()
    for name, features in candidate_feature_sets.items():
        for params in ParameterGrid(candidate_params):
            Ys_hierarchical_pred_train, Ys_hierarchical_pred_test, trace_hier, Ys_original_test, Ys_mean, Ys_stdv = run_hnn(gdf, features, params, label, n_cells)
            Ys_pred_rescaled_train = Ys_hierarchical_pred_train * np.array(Ys_stdv).reshape(-1,1) + np.array(Ys_mean).reshape(-1,1)
            Ys_pred_rescaled_test = Ys_hierarchical_pred_test * np.array(Ys_stdv).reshape(-1,1) + np.array(Ys_mean).reshape(-1,1)
            metrics = prediction_metrics(Ys_original_test, Ys_pred_rescaled_test, n_cells)
            rows.append({"feature_set": name, "model_params": json.dumps(params), **metrics})
    results = pd.DataFrame(rows)
    return results.sort_values(tuning_metric, ascending=tuning_metric != "R2").reset_index(drop=True)


#~~~~~~~~~~~~~~~~~~~~~~~~~~OPTIMIZATION~~~~~~~~~~~~~~~~~~~~~~~~~~#

def battery_deployment(y, y_true, n_cells, capacity_max):
    # Decision variables
    b = cp.Variable((n_cells), nonneg=True)

    # Define constraints
    con = []

    # Constant revenue approximation using pi_t intercepts to define a hyperplane
    con.append(cp.sum(b) <= capacity_max)
        
    obj = cp.Minimize(cp.max(y-b))

    prob = cp.Problem(obj, con)
    prob.solve(solver="HiGHs");

    realized_peak = np.max(y_true - b.value)
    return realized_peak, b.value