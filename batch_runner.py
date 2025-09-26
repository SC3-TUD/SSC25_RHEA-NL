# -*- coding: utf-8 -*-
"""
batch_runner.py
Author: asli-mutlu (2025)

Batch-run controller for RHEA model using ruamel.yaml to manage scenario configs.

Each scenario runs the RHEA model multiple times with user-defined parameters.
Results and logs are saved in structured folders based on scenario names.
"""

import os
import time
import logging
import pandas as pd
from ruamel.yaml import YAML
from model import RHEA_Model, log_model_parameters
from household import log_household_parameters

def log_model_parameters(scenario_name, model_kwargs, dataset_name=None, sample_size=None, use_sample=False):
    logging.info("=" * 60)
    logging.info(f"Scenario: {scenario_name}")
    logging.info("-" * 60)

    """Logs a structured summary of model parameters grouped by category."""
    logging.info("=" * 60)
    logging.info("RHEA MODEL CONFIGURATION")
    logging.info("=" * 60)

    logging.info(f"{'-' * 15} Dataset & Run Configuration {'-' * 15}")
    logging.info(f"Dataset: {dataset_name if dataset_name else model_kwargs.get('parcel_file', 'N/A')}")
    logging.info(f"Use Sample: {use_sample}")
    logging.info(f"Sample Size: {sample_size if use_sample else 'N/A'}")
    logging.info(f"Random Seed: {model_kwargs.get('random_seed')}")

    logging.info(f"{'-' * 20} Simulation Settings {'-' * 20}")
    logging.info(f"Years: {model_kwargs.get('years')}")
    logging.info(f"kY (steps per year): {model_kwargs.get('kY')}")
    logging.info(f"Flood Probability Scenario: {model_kwargs.get('flood_probability_scenario')}")
    logging.info(f"Update Income Distribution: {model_kwargs.get('update_income')}")
    logging.info(f"Use Market Trends: {model_kwargs.get('use_market_trends')}")
    logging.info(f"Seller Mode: {model_kwargs.get('seller_mode')}")

    logging.info(f"{'-' * 20} Household Behavior {'-' * 20}")
    logging.info(f"Buyer Utility Method: {model_kwargs.get('buyer_util_method')}")
    logging.info(f"Use RP Bias: {model_kwargs.get('use_RP_bias')} ({model_kwargs.get('RP_bias_distribution')})")
    logging.info(f"RP Bias (Normal): {model_kwargs.get('RP_bias_normal')}")
    logging.info(f"RP Bias (Beta): {model_kwargs.get('RP_bias_beta')}")
    logging.info(f"Use Uniform Residence Time: {model_kwargs.get('use_uniform_res_time')}")
    logging.info(f"Use Mortgage Debt: {model_kwargs.get('use_mortgage_debt')}")

    logging.info(f"{'-' * 20} Market Behavior {'-' * 20}")
    logging.info(f"Buyer Demand Multiplier: {model_kwargs.get('buyer_demand')}")
    logging.info(f"Listing Time Discount: {model_kwargs.get('listing_time_discount')}")
    logging.info(f"Failure Adjustment: {model_kwargs.get('failure_adjustment')}")
    logging.info(f"Max Failure Adjustment: {model_kwargs.get('max_failure_adjustment')}")
    logging.info(f"Price Margin Bounds: {model_kwargs.get('price_margin_bounds')}")

    logging.info(f"{'-' * 20} Adaptation Options {'-' * 20}")
    logging.info(f"NbS Mode: {model_kwargs.get('NbS_mode')}")

    logging.info("=" * 60 + "\n")

def sample_dataset(parcel_file, sample_size):
    df = pd.read_csv(parcel_file)
    flood_prone_ratio = df['FLOODPRONE'].mean()
    n_flood = int(sample_size * flood_prone_ratio)
    n_nonflood = sample_size - n_flood

    df_flood = df[df['FLOODPRONE'] == 1].sample(n=n_flood, replace=False)
    df_nonflood = df[df['FLOODPRONE'] == 0].sample(n=n_nonflood, replace=False)

    sampled = pd.concat([df_flood, df_nonflood])
    path = parcel_file.replace('.csv', f'_sampled_{sample_size}.csv')
    sampled.to_csv(path, index=False)
    return path


def run_batch(config_file=os.path.join(os.path.dirname(__file__), "scenarios.yaml")):
    yaml = YAML(typ='safe')
    with open(config_file, "r") as f:
        config = yaml.load(f)

    base_results_path = "your_own_path/RHEA/Results"  # Change this to your desired results path
    project_path = "your_own_path/RHEA"  # Change this to your project path
    dataset_path = os.path.join(project_path, "Data/KDE_Fprone_30.csv")
    distance_groups_csv = os.path.join(project_path, "Data/distance_groups_NbS_Bockarjova.csv")

    for scenario_name, scenario in config.items():
        if not isinstance(scenario, dict) or 'flood_probability_scenario' not in scenario:
            continue

        global_start_time = time.time()
        runs = scenario.get("runs", 5)
        kY = scenario.get("kY", 2)
        years = scenario.get("years", 30)
        steps = kY * years
        seeds = range(runs)

        sample_size = scenario.get("sample_size", None)
        use_sample = scenario.get("use_sample", False)
        dataset_file = sample_dataset(dataset_path, sample_size) if use_sample else dataset_path
        dataset_name = os.path.splitext(os.path.basename(dataset_file))[0]

        # Folder structure
        scenario_name_clean = scenario_name.replace(" ", "_")
        util_str = scenario.get("buyer_util_method", "EU_v1_Dutch")
        timestamp_folder = os.path.join(
            base_results_path,
            dataset_name,
            scenario_name_clean,
            util_str,
            time.strftime('%Y-%m-%d'),
            time.strftime('%H-%M')
        )
        os.makedirs(timestamp_folder, exist_ok=True)

        # Setup logger
        log_path = os.path.join(timestamp_folder, "model_logs.log")
        logging.shutdown()
        logging.getLogger().handlers.clear()
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(log_path), logging.StreamHandler()]
        )

        # TEMP seed just for model_kwargs preview
        seed = 0
        model_kwargs = {
            "random_seed": seed,
            "parcel_file": dataset_file,
            "distance_groups_csv": distance_groups_csv,
            "kY": kY,
            "years": years,
            "buyer_util_method": scenario.get("buyer_util_method", "EU_v1_Dutch"),
            "flood_probability_scenario": scenario.get("flood_probability_scenario", 0.0),
            "use_RP_bias": scenario.get("use_RP_bias", False),
            "RP_bias_distribution": scenario.get("RP_bias_distribution", "Normal"),
            "RP_bias_normal": tuple(scenario.get("RP_bias_normal", [0.0, 0.5])),
            "RP_bias_beta": tuple(scenario.get("RP_bias_beta", [4, 1.5])),
            "update_income": scenario.get("update_income", False),
            "use_market_trends": scenario.get("use_market_trends", False),
            "use_uniform_res_time": scenario.get("use_uniform_res_time", True),
            "use_mortgage_debt": scenario.get("use_mortgage_debt", False),
            "seller_mode": scenario.get("seller_mode", "Random"),
            "NbS_mode": scenario.get("NbS_mode", "distance_based"),
            "buyer_demand": scenario.get("buyer_demand", 1),
            "listing_time_discount": scenario.get("listing_time_discount", 0.0),
            "failure_adjustment": scenario.get("failure_adjustment", 0.00),
            "max_failure_adjustment": scenario.get("max_failure_adjustment", 0.00),
            "price_margin_bounds": tuple(scenario.get("price_margin_bounds", [-0.0, 0.0]))
        }

       
        # Log once per scenario
        # log_batch_run_config(scenario_name, model_kwargs)
        log_model_parameters(scenario_name, model_kwargs, dataset_name=dataset_name, sample_size=sample_size, use_sample=use_sample)

        for i, seed in enumerate(seeds):
            model_kwargs["random_seed"] = seed  # Update seed for this run

            logging.info(f"Starting run {i+1} / {runs}")
            tic = time.time()

            model = RHEA_Model(**model_kwargs)

            for j in range(steps):
                logging.info(f"{'-' * 10} Step {j+1}/{steps} {'-' * 10}")
                model.step(run_number=i)

            runtime = int(time.time() - tic)
            mins, secs = divmod(runtime, 60)
            logging.info(f"Run completed in {mins:02d}:{secs:02d}")

            # Save output
            model_vars = model.datacollector.get_model_vars_dataframe()
            agent_vars = model.datacollector.get_agent_vars_dataframe()
            model_vars.to_pickle(os.path.join(timestamp_folder, f"model_vars_[seed{seed}].pkl"))
            agent_vars.to_pickle(os.path.join(timestamp_folder, f"agent_vars_[seed{seed}].pkl"))
            model.export_income_group_data(os.path.join(timestamp_folder, f"income_group_distribution_[seed{seed}].csv"))
            model.export_income_group_bounds(f"{timestamp_folder}/income_group_bounds_[seed{seed}].csv")


            logging.info(f"Results saved to: {timestamp_folder}")

        logging.info(f"🏁 Finished scenario: {scenario_name_clean} ({runs} runs)\n")
        total_runtime = time.time() - global_start_time
        mins, secs = divmod(total_runtime, 60)
        logging.info(f"TOTAL runtime: {int(mins)}m {int(secs)}s")


if __name__ == "__main__":
    run_batch()
