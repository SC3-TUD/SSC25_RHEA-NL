# -*- coding: utf-8 -*-

"""

run.py
Run the RHEA model for single-scenario analysis.

Author: asli-mutlu (2025), lizverbeek (2023)

"""

import os
import time
import pandas as pd
import logging 
import json

from ruamel.yaml import YAML
from model import RHEA_Model
from model import log_model_parameters
from household import log_household_parameters


print(os.getcwd())


"""
===========================================
              MODEL CONFIGURATION
===========================================

>> RUN SETTINGS <<
years:                Number of years to run the model
kY:                   Number of timesteps per year
steps:                Total model timesteps (years * kY)
runs:                 Number of simulation runs
random_seeds:         Range of random seeds for different runs

>> FLOOD PROBABILITY SCENARIOS <<
0.02:                 Before defense (1:50 flood risk)
0.004:                After defense (1:250 flood risk)

>> UTILITY FUNCTIONS <<
EU_v1_Dutch:          Expected Utility (for flood probabilities 0.02 and 0.004)
EU_v1_Dutch_Env:      Expected Utility with Environmental NbS Amenities (for 0.004)

>> AGENT BEHAVIOR SETTINGS <<
use_market_trends:    Boolean (True/False) - Whether to incorporate market trends
use_RP_bias:          Boolean (True/False) - Whether to include HH risk perception bias
use_uniform_res_time: Boolean (True/False) - Whether all HH agents have the same residence time
use_mortgage_debt:    Boolean (True/False) - Whether sellers set the minimum ask price based on remaining mortgage debt
seller_mode:
  "Random"          - Sellers are selected randomly.
  "Probabilistic"   - Sellers are selected based on residence time probabilities.

>> NBS CONFIGURATION <<
NbS_mode:           
  "uniform"         - Assumes evenly distributed NbS influence within a 2 km buffer.
  "distance_based"  - Uses distance groups from `distance_groups_csv` to distribute NbS influence.

>> SELLER SELECTION MODE <<
seller_mode:
  "Random"          - Sellers are selected randomly.
  "Probabilistic"   - Sellers are selected based on residence time probabilities.

===========================================
"""

# -------------------------------------- #
#        USER CONFIGURATION SECTION      #
# -------------------------------------- #

project_path = "your_own_path_here/"  # <-- CHANGE THIS to your project path
results_path = "your_own_path_here/Results/"  # <-- CHANGE THIS to your desired results path

datasets = [f"{project_path}Data/KDE_Fprone_30.csv"]
distance_groups_csv = f"{project_path}Data/distance_groups_NbS_Bockarjova.csv"

# Simulation settings
years = 30
kY = 2
steps = years * kY
runs = 3
random_seeds = range(runs)

# Sampling settings
sample_size = 3000
use_sample = True

# Scenario configuration
valid_combinations = [
    ("EU_v1_Dutch", 0.02),
    # ("EU_v1_Dutch", 0.004),
    # ("EU_v1_Dutch_Env", 0.004)
]


# Agent behavior & model flags
update_income = True             # Enable/Disable dynamic income
use_market_trends = False         # Enable/Disable market trends
use_RP_bias = False               # Enable/Disable risk perception bias
use_uniform_res_time = True      # Use same residence time for all agents
use_mortgage_debt = False          # Enable/Disable mortgage debt constraint
seller_mode = "Random"            # Can be "Random" or "Probabilistic"
RP_bias_distribution = "Beta"     # Can be "Normal" or "Beta"
NbS_mode = "distance_based"       # Can be "uniform" or "distance_based"

# ------------------------------------------------ #
# ------------------- SAMPLE --------------------- #
# ------------------------------------------------ #

def sample_dataset(parcel_file, sample_size):
    df = pd.read_csv(parcel_file)

    # Ensure flood-prone ratio is maintained
    flood_prone_ratio = df['FLOODPRONE'].mean()
    n_flood_prone = int(sample_size * flood_prone_ratio)
    n_non_flood_prone = sample_size - n_flood_prone

    # Sample separately
    flood_prone_sample = df[df['FLOODPRONE'] == 1].sample(n=n_flood_prone, replace=False)
    non_flood_prone_sample = df[df['FLOODPRONE'] == 0].sample(n=n_non_flood_prone, replace=False)

    # Combine samples
    sampled_parcel_data = pd.concat([flood_prone_sample, non_flood_prone_sample])

    # Save sampled dataset
    sampled_path = parcel_file.replace('.csv', f'_sampled_{sample_size}.csv')
    sampled_parcel_data.to_csv(sampled_path, index=False)
    
    return sampled_path

# ------------------------------------------------ #
# --------------- MAIN RUN LOOP ------------------ #
# ------------------------------------------------ #

# base_results_path = "/Users/aslimutlu/Desktop/Results"
global_start_time = time.time()

for dataset in datasets:
    dataset_file = sample_dataset(dataset, sample_size) if use_sample else dataset
    dataset_name = os.path.splitext(os.path.basename(dataset_file))[0]

    for buyer_util_method, flood_prob in valid_combinations:
        bias_str = "biased" if use_RP_bias else "unbiased"

        # Create results folder structure
        foldername = os.path.join(
            results_path,
            buyer_util_method,
            dataset_name,
            f"FP_{flood_prob}_{bias_str}",
            time.strftime('%Y-%m-%d'),
            time.strftime('%H-%M')
        )
        os.makedirs(foldername, exist_ok=True)

        # Setup logging
        log_filename = os.path.join(foldername, "model_logs.log")
        logging.shutdown()
        logging.getLogger().handlers.clear()

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(log_filename), logging.StreamHandler()]
        )
        
        logging.info(
            f"\n{'=' * 60}"
            f"\n{'-' * 20} Simulation Settings {'-' * 20}"
            f"\nDataset: {dataset_name}"
            f"\nFP: {flood_prob}"
            f"\nUtility: {buyer_util_method}"
            f"\nUse Sample: {use_sample}"
            f"\nSample Size: {sample_size}"
            f"\n{'-' * 20} Household Behavior {'-' * 20}"
            f"\nNbS Mode: {NbS_mode}"
            f"\nSeller Mode: {seller_mode}"
            f"\nUse Mortgage Debt: {'See HH MIN_ACCEPTABLE_BID_RATIO' if not use_mortgage_debt else use_mortgage_debt}"
            f"\nUse Market Trends: {use_market_trends}"
            f"\nUse RP Bias: {use_RP_bias} ({RP_bias_distribution if use_RP_bias else None})"
            f"\n{'=' * 60}"
        )

      # Build model_kwargs early using a dummy seed
        model_kwargs = {
            "random_seed": random_seeds[0],  # Pick the first one
            "parcel_file": dataset_file,
            "distance_groups_csv": distance_groups_csv,
            "kY": kY,
            "years": years,
            "buyer_util_method": buyer_util_method,
            "flood_probability_scenario": flood_prob,
            "update_income": update_income,
            "use_market_trends": use_market_trends,
            "use_RP_bias": use_RP_bias,
            "RP_bias_distribution": RP_bias_distribution,
            "use_uniform_res_time": use_uniform_res_time,
            "use_mortgage_debt": use_mortgage_debt,
            "seller_mode": seller_mode,
            "NbS_mode": NbS_mode,
        }

        # Log model and household parameters once
        log_model_parameters(model_kwargs=model_kwargs)


        for i, random_seed in enumerate(random_seeds):
            logging.info(f"Run {i+1} | Random Seed: {random_seed}")
            tic = time.time()

            model_kwargs = {
                "random_seed": random_seed,
                "parcel_file": dataset_file,
                "distance_groups_csv": distance_groups_csv,
                "kY": kY,
                "years": years,
                "buyer_util_method": buyer_util_method,
                "flood_probability_scenario": flood_prob,
                "update_income": update_income,
                "use_market_trends": use_market_trends,
                "use_RP_bias": use_RP_bias,
                "RP_bias_distribution": RP_bias_distribution,
                "use_uniform_res_time": use_uniform_res_time,
                "use_mortgage_debt": use_mortgage_debt,
                "seller_mode": seller_mode,
                "NbS_mode": NbS_mode,
            }

            model = RHEA_Model(**model_kwargs)

            for j in range(steps):
                logging.info(f"{'-' * 10} Step {j+1}/{steps} {'-' * 10}")
                model.step(run_number=i)

            # ------------------------------------------------ #
            # ---------------- STORE OUTPUT ------------------ #
            # ------------------------------------------------ #

            # Calculate and log runtime
            runtime = time.time() - tic
            logging.info(f"Run time: {int(runtime//60)}m {int(runtime%60)}s")

            # Save data
            model_vars = model.datacollector.get_model_vars_dataframe()
            agent_vars = model.datacollector.get_agent_vars_dataframe()

            model_filename = f"model_variables_[seed{random_seed}].pkl"
            agent_filename = f"agent_variables_[seed{random_seed}].pkl"

            model_vars.to_pickle(os.path.join(foldername, model_filename))
            agent_vars.to_pickle(os.path.join(foldername, agent_filename))
            
            # Save additional outputs
            model.export_income_group_data(f"{foldername}/income_group_distribution_[seed{random_seed}].csv")
            model.export_income_group_bounds(f"{foldername}/income_group_bounds_[seed{random_seed}].csv")

            # Save run config
            with open(os.path.join(foldername, f"run_config_seed{random_seed}.json"), "w") as f:
                json.dump(model_kwargs, f, indent=2)

            logging.info(f"Output saved in: {foldername}\n")

logging.info(f"{'=' * 20} FINISHED {len(random_seeds)} runs {'=' * 20}")
total_runtime = time.time() - global_start_time
mins, secs = divmod(total_runtime, 60)
logging.info(f"TOTAL TIME: {int(mins)}m {int(secs)}s")
