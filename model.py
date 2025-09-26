# -*- coding: utf-8 -*-

"""

@author: asli-mutlu (2024 & 2025)
@author: lizverbeek (2023)

Model class for the Risk and Hedonics in Empirical Agent-based (RHEA)
land market model.

The RHEA model simulates the aggregated impact of household residential
location choices under natural hazard risks. The model consists of realtor
and household agents forming ask and bid prices from adaptive price
expectations. Households are heterogeneous in income, risk perceptions and
preferences for coastal amenities.

The implementation of the RHEA model is based on the Python Mesa framework
for agent-based modeling (https://mesa.readthedocs.io/en/stable/) and is
written in Python version 3.10. 

"""

import numpy as np
import pandas as pd
import heapq
import math
import matplotlib.pyplot as plt
import os
import bisect
import logging

from ruamel.yaml import YAML
from mesa import Model
from mesa.time import StagedActivation
from mesa.datacollection import DataCollector
from household import Household
from parcel import Parcel
from realtor import Realtor

# # Initialize logging
# logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

MORTGAGE_YEARS = 30          # Mortgage duration (years)
ANNUAL_MORTGAGE_INTEREST = 0   # Realistic values for the Dutch market: 0.03; 0.04; 0.05. Use 0 for linear repayment.


# TRAVEL_COSTS = 0.284         # Travel costs per unit of distance
NEW_BUYER_COEF = 0.85        # Additional buyer/seller ratio parameter ## CHECK 1.1, #0.8 original is 0.7
# F_INCOME = 0.20              # Max fraction of income spent on housing # org: 0.3
F_INCOME_BY_GROUP = {        #
    1: 0.30,
    2: 0.275,
    3: 0.25,
    4: 0.225,
    5: 0.20
}
F_LEAVING = 0.7              # Fraction of sellers leaving area after sale
F_FLOOD_DAMAGE = 0.15        # Percentage of house value damaged in case of flood
MARKET_SUBSET = 10           # Subset size of properties seen by buyers 
BUYER_TIMELIMIT = 2          # Max time on the market for buyers (in years)
SELLER_TIMELIMIT = 2         # Max time on the market for sellers
NOT_MOVING_YEARS = 2          # Wait time after recently moving (in years) # ASLI: original was 0.5
YEARS_TRANS_HIST = 2         # Repetitive parameter - Realtor 
RES_TIME_YEARS = (17, 1.5)   # Years of average residence time and standard deviation
# BUYER_DEMAND = 1          # Number of buyer for each seller (10% more demand)

# Define the number of income groups
N_INCOME_GROUPS = 5          # Change this to 10 for deciles, 5 for quintiles, etc.
INCOME_GROUP_FRACTION = 1.0 / N_INCOME_GROUPS  # Automatically calculates the fraction per group


# ------------------------------------------------ #
# ----------- DATACOLLECTION FUNCTIONS ----------- #
# ------------------------------------------------ #
def count_by_status(model, market_status):
    """Get agent count by market status ("Buyer", Seller" or "Inactive")."""
    agent_count = sum(1 for hh in model.households
                      if hh.market_status == market_status)
    return agent_count



class RHEA_Model(Model):
    """Model class for the RHEA model. 

    Default Model Configuration:
    ----------------------------
    These defaults represent a baseline equilibrium test case with:

    - No flood risk                    --> (flood_probability_scenario=0.02)
    - No risk perception bias          --> (use_RP_bias=False)
    - No market trends                 --> (use_market_trends=False)
    - No listing time penalty          --> (listing_time_discount=0.0)
    - No bidding or pricing stragety   --> (price_margin_bounds=(-0.0, 0.0), failure_adjustment=0.0)
    - Balanced demand-supply           --> (buyer_demand = 1)

    To test realistic or experimental settings, use scenario files via `batch_runner.py`.
    """

    def __init__(self, random_seed, parcel_file, distance_groups_csv,
             kY=2, years=30,
             F_sale=(0.10, 0.01), F_buyer=(0.11, 0.01),
             flood_probability_scenario=0.0,
             update_hedonics=True, update_income=False,
             buyer_util_method="EU_v1_Dutch",
             seller_mode="Random", NbS_mode="distance_based",
             NbS_prefs_uniform=(0.045, 0.055),
             use_sample=False, sample_size=None,
             use_market_trends=False, use_RP_bias=False,
             use_uniform_res_time=True, use_mortgage_debt=False,
             flood_damage=0.17,
             lower_bid_limit=0.75, min_acceptable_bid_ratio=0.70,
             listing_time_discount=0.0,
             RP_bias_distribution="Normal",
             RP_bias_normal=(0.0, 0.5), RP_bias_beta=(4, 1.5),
             buyer_demand=1.0,
             price_margin_bounds=(-0.0, 0.0),
             buyer_market_trend_sensitivity=0.05,
             failure_adjustment=0.0, max_failure_adjustment=0.05,
             seller_market_trend_sensitivity=0.05
             ):    

        logging.info("Initializing RHEA Model...")
        """Initialization of the RHEA model.

        Args:
            random_seed (int):                  Seed value for consistent random number generation.
            parcel_file (str):                  Path to the CSV file containing initial parcel data.
            distance_groups_csv (str):          Path to CSV file with distance-to-NbS group ratios and coefficients.
            kY (int):                           Number of timesteps per year.
            years (int):                        Number of years to simulate (total timesteps = years * kY).
            
            F_sale (tuple):                     Mean and std dev of the fraction of sellers each timestep.
            F_buyer (tuple):                    Mean and std dev of the fraction of buyers each timestep.

            flood_probability_scenario (float): Annual flood probability (e.g., 0.02 for 1-in-50-year flood).
            update_hedonics (bool):             If True, update the regression-based price function at each step.
            buyer_util_method (str):            Utility function used by households. Options: "EU_v1_Dutch", "EU_v1_Dutch_Env".
            
            seller_mode (str):                  Mode to assign sellers each step. Options: "Random" or "Probabilistic".
            NbS_mode (str):                     Distribution of NbS influence. "uniform" for flat effect, "distance_based" for distance-decay effect.
            NbS_prefs_uniform (tuple):          Mean and std dev for household preferences toward NbS (used only in "uniform" mode).

            use_sample (bool):                  Whether to use a sampled subset of the full dataset.
            sample_size (int):                  Number of parcels to include when sampling is enabled.

            use_market_trends (bool):           Whether households adjust behavior based on recent market price trends.
            use_RP_bias (bool):                 Whether households misperceive flood risk.
            use_uniform_res_time (bool):        If True, all households have the same residence time.
            use_mortgage_debt (bool):           Whether sellers consider remaining mortgage debt when setting ask price.

            flood_damage (float):               Share of property value expected to be lost in case of a flood.
            lower_bid_limit (float):            Minimum ratio of bid price to household budget (e.g., 0.75)
            min_acceptable_bid_ratio (float):   Minimum acceptable bid as a percentage of the property's last transaction price (i.e. purchase price of seller).

            listing_time_discount (float):      Percent discount per year that buyers apply to properties with long listing times.

            RP_bias_distribution (str):         "Normal" or "Beta" distribution to model risk perception bias.
            RP_bias_normal (tuple):             Mean and std dev for normally-distributed RP bias.
            RP_bias_beta (tuple):               Alpha and beta parameters for beta-distributed RP bias.

            buyer_demand (float):               Demand pressure factor (e.g., 1.0 = balanced, 1.25 = excess demand).
            price_margin_bounds (tuple):        Range from which each household draws its initial price margin (±% around estimated price).
            
            buyer_market_trend_sensitivity (float):  Strength of buyer response to market trends (used when market trend is enabled).
            failure_adjustment (float):              Increment in bid (buyers) or decrement in ask price (sellers) per failed trade attempt.
            max_failure_adjustment (float):          Maximum cumulative adjustment allowed from failed attempts.
            seller_market_trend_sensitivity (float): Strength of seller response to market trends.

    Returns:
        RHEA_Model: An initialized agent-based housing market model.
            
        """

        # -- SCHEDULE INITIALIZATION -- #
        self.current_id = 0
        stage_list = ["stage0", "stage1", "stage2", "stage3", "stage4"]
        self.schedule = StagedActivation(self, stage_list)
        # -------------------------------

        # -- REGULATE STOCHASTICITY -- #
        # Separate random generator for household initialization
        self.rng_init = np.random.default_rng(random_seed)
        # Random generator for rest of dynamics
        self.rng = np.random.default_rng(random_seed + 1)
        if seller_mode == "Random":
            # Separate random generator if seller selection is random
            self.rng_random_sellers = np.random.default_rng(random_seed + 2)
        # ------------------------------

        # -- INITIALIZATION -- #
        # Save model setting
        self.update_hedonics = update_hedonics
        self.update_income = update_income
        self.buyer_util_method = buyer_util_method
        self.flood_probability_scenario = flood_probability_scenario
        # logging.debug(f"Model flood prob: {flood_probability_scenario}")
       
        
        # Market Trend Tracking and Settings
        self.use_market_trends = use_market_trends  # Enable market trends or use default CSV-based bid margins
        self.market_trend_history = []  # Stores price differences over time
        self.income_group_bounds_history = []
        self.market_trend_window = 5  # Default rolling window size (adjustable)
        self.current_market_trend = 0  # Default market trend (neutral at start)
        self.buyer_market_trend_sensitivity = buyer_market_trend_sensitivity
        self.failure_adjustment = failure_adjustment
        self.max_failure_adjustment = max_failure_adjustment
        self.seller_market_trend_sensitivity = seller_market_trend_sensitivity
        self.use_RP_bias = use_RP_bias
        self.use_uniform_res_time = use_uniform_res_time
        self.use_mortgage_debt = use_mortgage_debt
        self.RP_bias_distribution = RP_bias_distribution
        self.RP_bias_normal = RP_bias_normal
        self.RP_bias_beta = RP_bias_beta
        self.buyer_demand = buyer_demand
        self.flood_damage = flood_damage

        self.lower_bid_limit = lower_bid_limit
        self.NbS_prefs_uniform = NbS_prefs_uniform
        self.min_acceptable_bid_ratio = min_acceptable_bid_ratio
        self.listing_time_discount = listing_time_discount
        

        # Initialize model parameters
        self.kY = kY
        self.years = years
        self.seller_mode = seller_mode
        self.new_buyer_coef = NEW_BUYER_COEF
        self.mortgage_years = MORTGAGE_YEARS
        self.mortgage_interest_monthly = ANNUAL_MORTGAGE_INTEREST * 12 # Convert yearly to monthly
        self.F_sale = F_sale
        self.F_buyer = F_buyer

        # logging.debug(f"Init F_sale: {self.F_sale}\nInit F_buyer: {self.F_buyer}")
        # self.F_income = F_INCOME
        self.F_leaving = F_LEAVING
        self.market_subset = MARKET_SUBSET
        self.buyer_timelimit = BUYER_TIMELIMIT
        self.seller_timelimit = SELLER_TIMELIMIT
        self.not_moving_years = NOT_MOVING_YEARS
        self.not_moving_steps = np.ceil(NOT_MOVING_YEARS * kY) #ASLI replace it with avg_res_time

        # Average residence time in years
        self.res_time_years_avg = RES_TIME_YEARS[0]
        self.res_time_years_sd = RES_TIME_YEARS[1]

        if self.use_uniform_res_time:
            self.res_time_years_sd = 0
        # logging.debug(f"standard dev: {self.res_time_years_sd}")
        # Average residence time in steps
        self.avg_res_time_steps = self.res_time_years_avg * kY

        # self.current_market_condition = "Neutral" # ASLI # Default condition
        self.years_trans_hist = YEARS_TRANS_HIST # ASLI # Default condition
        self.n_income_groups =  N_INCOME_GROUPS # ASLI
        self.income_group_fraction = INCOME_GROUP_FRACTION # ASLI
        self.income_group_data = []  # Stores income group distribution per timestep
        self.price_margin_bounds = price_margin_bounds

        # Call functions to calculate F_sale and F_buyer
        self.F_sale = self.proportion_of_sellers()
        self.F_buyer = self.proportion_of_buyers()

        # logging.debug(f"Updated F_sale: {self.F_sale}\nUpdated F_buyer: {self.F_buyer}")

        # ------------------------------------------------ #
        # ------------ AGENT INITIALIZATION -------------- #
        # ------------------------------------------------ #
       
        # Select case study
        if use_sample and sample_size:
            parcel_file = parcel_file.replace(".csv", f"_sampled_{sample_size}.csv")

        self.parcel_file = parcel_file
        logging.info(f"Loading parcel data from: {parcel_file}")
        parcel_data = pd.read_csv(parcel_file)
        logging.info(f"Number of parcels loaded: {len(parcel_data)}")

        self.dataset_name = parcel_file.split("/")[-1].split(".")[0]

        # Initialize lists for parcels and households
        self.parcels = []
        self.households = []

        # Set NbS mode
        self.NbS_mode = NbS_mode # "uniform" or "distance_based"

        # Load distance groups data from csv
        self.distance_groups_df = pd.read_csv(distance_groups_csv)
        # print(self.distance_groups_df)

        #CH load income type:
        self.median_income = None

        # Initialize households and parcels
        self.initialize_households(parcel_file)

        # Initialize realtor and transaction history
        self.realtor = Realtor(self)
        self.schedule.add(self.realtor)
        self.transactions = {}
        
        
        # ------------------------------------------------ #
        # -------- INITIALIZE OUTPUT COLLECTION ---------- #
        # ------------------------------------------------ #

        model_reporters = {"Households": lambda m: len(m.households),
                            "N_inactive": lambda m: count_by_status(m, "Inactive"),
                            "N_init_sellers": lambda m: count_by_status(m, "Seller") + len(m.transactions),
                            "N_init_buyers": lambda m: count_by_status(m, "Buyer") + len(m.transactions),
                            "N_Failed_sellers": lambda m: count_by_status(m, "Seller"),
                            "N_Failed_buyers": lambda m: count_by_status(m, "Buyer"), 
                            "N_Successful_transactions": lambda m: len([trans["Seller ID"] 
                                                for trans in m.transactions.values()]),                      
                            "Successful sellers": lambda m: [trans["Seller ID"]
                                                for trans in m.transactions.values()],
                            "Successful buyers": lambda m: [trans["Buyer ID"]
                                                for trans in m.transactions.values()],
                            "Sold properties": lambda m: [prop.unique_id for prop
                                                in m.transactions.keys()],
                            "P_floodprone": lambda m: [trans["P_floodprone"] for trans
                                                in m.transactions.values()],
                            "P_NbS_distance": lambda m: [trans["P_NbS_distance"] for trans
                                                in m.transactions.values()],
                            "P_ask": lambda m: [trans["P_ask"] for trans
                                                in m.transactions.values()],
                            "P_trans": lambda m: [trans["P_trans"] for trans
                                                in m.transactions.values()],
                            "P_exp_flood_loss": lambda m: [trans["P_exp_flood_loss"] for trans
                                                in m.transactions.values()],
                            "P_listing_time": lambda m: [trans["P_listing_time"] for trans
                                                in m.transactions.values()],
                            #    "Market Trend": lambda m: m.current_market_trend,
                            
                            "Trans history": lambda m: m.realtor.history_count, ## double check!!
                           }
        if self.update_hedonics:
            model_reporters["Regression variables"] = (lambda m:
                                                   m.realtor.get_regression_coefs()[0])
            model_reporters["Regression coefs"] = (lambda m:
                                                   m.realtor.get_regression_coefs()[1])
        ## ASLI: add expected damage, expected price trend, calculated utility (if any) to the agent reporters
        agent_reporters = {# ---------- HOUSEHOLD VARIABLES ------------#
                            "Type": (lambda a: "Household"
                                    if type(a) == Household else "Realtor"),
                            "Market status": (lambda a: a.market_status
                                                if type(a) == Household else None),
                            "Flood probability": (lambda a:a.flood_probability_scenario
                                        if type(a) == Household else None),
                            "Income": (lambda a: a.income
                                        if type(a) == Household else None),
                            "Base price margin": (lambda a: a.base_price_margin
                                        if type(a) == Household else None),
                            "Adjusted price margin": (lambda a: a.price_margin
                                        if type(a) == Household else None),
                            "Property ID": (lambda a: a.property.unique_id
                                            if (type(a) == Household) and
                                                (a.property is not None) else None),
                            "Property realtor price": (lambda a: a.property.market_price 
                                                if (type(a) == Household) and
                                                    (a.property is not None) else None),
                            "Property ask price": (lambda a: a.property.ask_price 
                                                if (type(a) == Household) and
                                                    (a.property is not None) else None),
                            "Seller min acceptable bid": (lambda a: a.min_acceptable_bid
                                                if (type(a) == Household) and (a.market_status == "Seller") else None),
                            "Property last transaction price": (lambda a: a.property.current_price 
                                                if (type(a) == Household) and 
                                                    (a.property is not None) else None),
                            "Property floodprone": (lambda a: a.property.d_floodprone 
                                                if (type(a) == Household) and
                                                    (a.property is not None) else None),
                            "Property NbS distance": (lambda a: getattr(a.property, "distance_group", 0) 
                                                if (type(a) == Household) and
                                                    (a.property is not None) else 0),
                            "ResTime Objective FP": (lambda a: a.objective_FP
                                                if (type(a) == Household) else None),
                            "ResTime Perceived FP": (lambda a: a.perceived_FP
                                                if (type(a) == Household) else None),
                            "Property N sales": (lambda a: a.property.N_sales
                                                if (type(a) == Household) and
                                                    (a.property is not None) else None),
                            "Agent N Tr No Success": (lambda a: a.n_tr_nosuccess
                                                if type(a) == Household else None),
                            "RP bias": (lambda a: a.RP_bias
                                                if type(a) == Household else None),
                            "NbS preference": (lambda a: a.NbS_prefs
                                        if type(a) == Household else None)                                                                            
                           }
        self.datacollector = DataCollector(model_reporters=model_reporters,
                                           agent_reporters=agent_reporters)

        # Collect data for initialization phase
        self.datacollector.collect(self)

    logging.info("Model initialization complete.")

    # ------------------------------------------------ #
    # -------- MODEL INITIALIZATION FUNCTIONS -------- #
    # ------------------------------------------------ #
    def initialize_households(self, parcel_file):
        """Initialize households with properties and assign incomes based on property prices."""
        # Load parcel data
        parcel_data = pd.read_csv(parcel_file)

        # Step 1: Create parcels first
        self.parcels = []
        for index, row in parcel_data.iterrows():
            parcel = self.add_parcel(row)

        # Step 2: Gather all initial prices for threshold computation
        prices = sorted([prop.initial_price for prop in self.parcels])
        price_thresholds = [
            prices[int(len(prices) * self.income_group_fraction * i)]
            for i in range(1, self.n_income_groups)
        ]

        # Step 3: Create households with matching F_income per income group
        self.households = []
        for parcel in self.parcels:
            # Determine income group based on parcel price
            price = parcel.initial_price
            income_group = next(
                (i + 1 for i, threshold in enumerate(price_thresholds) if price <= threshold),
                self.n_income_groups
            )
            F_income = F_INCOME_BY_GROUP[income_group]
            income = price / (F_income * self.mortgage_years)

            # Create and assign household
            hh = self.add_household(
                income=income,
                F_income=F_income,
                income_group=income_group,
                price_margin_bounds=self.price_margin_bounds)
            hh.property = parcel
            parcel.owner = hh
            hh.income = income
            hh.F_income = F_income  # Save this on the household
            hh.income_group = income_group
            hh.budget = int(F_income * income * self.mortgage_years)
            hh.update_search_budget()
            # 🔍 Debug print
            logging.debug(f"[INIT HH] ID: {hh.unique_id} | Income: {income:,.2f} | Group: {income_group} | F_income: {F_income} | Budget: {hh.budget} | Parcel Price: {price}")


        # Calculate the income distribution
        self.calculate_income_distribution()

        logging.info(f"✅ Households initialized using group-based F_income.")


    def add_parcel(self, parcel_chars):
        """Create new parcel and add to the model. """
        parcel = Parcel(self, parcel_chars)

        # Assign distance-to-NbS groups
        parcel.assign_NbS_distance_group()

        self.parcels.append(parcel)
        return parcel
    
    def add_household(self, income, F_income, income_group, price_margin_bounds):
        """Create a new household agent with assigned income and income group.

        Args:
            income (float): Annual household income.
            F_income (float): Fraction of income allocated to housing (affordability ratio).
            income_group (int): Income group identifier (e.g., 1 to 5).

        Returns:
            Household: Initialized household agent.
        """
        hh = Household(
            model=self,
            income=income,
            F_income=F_income,
            income_group=income_group,
            price_margin_bounds=self.price_margin_bounds
        )

        self.schedule.add(hh)
        self.households.append(hh)
        return hh

    def calculate_income_distribution(self):
        """Calculate and store income group thresholds and bounds for sampling."""

        if not self.households:
            logging.warning("No household incomes available. Skipping income group calculation.")
            self.income_groups = []
            self.income_group_bounds = []
            return

        # Sort only once at initialization
        self.households.sort(key=lambda hh: hh.income)
        incomes = np.array([hh.income for hh in self.households])

        # Determine dynamic income thresholds for each group
        self.income_groups = [
            incomes[int(len(incomes) * self.income_group_fraction * i)]
            for i in range(1, self.n_income_groups)
        ]

        # Store (low, high) bounds for each group
        self.income_group_bounds = []
        for i in range(self.n_income_groups):
            if i == 0:
                low = min(incomes)
                high = self.income_groups[0]
            elif i == self.n_income_groups - 1:
                low = self.income_groups[-1]
                high = max(incomes)
            else:
                low = self.income_groups[i - 1]
                high = self.income_groups[i]
            self.income_group_bounds.append((low, high))

        
        income_group_ranges = [f"{low:,.0f} - {high:,.0f}" for (low, high) in self.income_group_bounds]

    def collect_income_group_distribution(self, step, run):
        """Collects and stores the number of households per income group for flood-prone and non-flood-prone areas."""

        # Ensure income group thresholds are available
        if not hasattr(self, "income_groups") or not self.income_groups:
            self.calculate_income_distribution()

        # Initialize distribution dictionaries
        flood_prone_distribution = {f"FP_IncomeGroup_{i+1}": 0 for i in range(self.n_income_groups)}
        non_flood_prone_distribution = {f"NonFP_IncomeGroup_{i+1}": 0 for i in range(self.n_income_groups)}

        for hh in self.households:
            income = hh.income
            flood_prone = hh.property.d_floodprone if hh.property else 0  # 1 if flood-prone, 0 otherwise

            # Assign income group based on thresholds
            income_group = next(
                (i + 1 for i, threshold in enumerate(self.income_groups) if income <= threshold),
                self.n_income_groups
            )

            # Categorize household as flood-prone or non-flood-prone
            if flood_prone:
                flood_prone_distribution[f"FP_IncomeGroup_{income_group}"] += 1
            else:
                non_flood_prone_distribution[f"NonFP_IncomeGroup_{income_group}"] += 1

        # Store the step data with run information
        row = {"Run": run, "Step": step, "Year": step / self.kY}
        row.update(flood_prone_distribution)
        row.update(non_flood_prone_distribution)

        self.income_group_data.append(row)

    def get_income_bounds_for_group(self, group):
        """Returns the (low, high) income bounds for a given income group."""
        if group < 1 or group > self.n_income_groups:
            raise ValueError(f"Invalid income group: {group}")

        return self.income_group_bounds[group - 1]



    def export_income_group_data(self, filename):
        """Exports household income group distribution to a CSV file."""

        # Convert stored income group data to a DataFrame
        df = pd.DataFrame(self.income_group_data)

        # Save as CSV
        df.to_csv(filename, index=False)
        
        logging.info(f"✅ Income group distribution data exported to {filename}")

    def record_income_group_bounds(self, step, run):
        """Records current income group bounds."""
        if not hasattr(self, "income_group_bounds") or not self.income_group_bounds:
            return  # Skip if not calculated yet

        row = {"Run": run, "Step": step, "Year": step / self.kY}
        for i, (low, high) in enumerate(self.income_group_bounds):
            row[f"Group_{i+1}_Low"] = low
            row[f"Group_{i+1}_High"] = high

        self.income_group_bounds_history.append(row) 

    def export_income_group_bounds(self, filename):
        """Exports the income group bounds recorded over time to CSV."""
        df = pd.DataFrame(self.income_group_bounds_history)
        df.to_csv(filename, index=False)
        logging.info(f"✅ Income group bounds exported to {filename}")

        
    def remove_household(self, hh):
        """Remove a household object from the model. """
        self.households.remove(hh)
        self.schedule.remove(hh)
        del hh

    def update_parcel_age(self):
        """Update age of all parcels in the model. """
        for parcel in self.parcels:
            parcel.parcel_characteristics["AGE"] += 1

    
    # ------------------------------------------------ #
    # -------------- TRADING FUNCTIONS --------------- #
    # ------------------------------------------------ #
    def proportion_of_sellers(self):
        """
        Calculate the proportion of houses available at time t based on turnover rate.

        Returns:
        - proportion_of_sale (float): The proportion of houses available at time t.
        """
        turnover_rate = 1 / (self.avg_res_time_steps)
        proportion_of_sale = math.ceil((1 - math.exp(-turnover_rate)) * 100) / 100.0
        return (proportion_of_sale, 0.005)

    def proportion_of_buyers(self):
        """
        Calculate the proportion of buyers entering the market at time t.

        Returns:
        - proportion_of_buyers (float): The proportion of buyers at time t.
        """
        turnover_rate = 1 / (self.avg_res_time_steps)
        proportion_of_sale = math.ceil((1 - math.exp(-turnover_rate)) * 100) / 100.0
        proportion_of_buyers = proportion_of_sale * self.buyer_demand
        return (proportion_of_buyers, 0.005)
    
    def assign_sellers(self, F_sale):
        """
        Assigns households as sellers based on a probabilistic function of residence time.

        Args:
            F_sale (tuple):     Mean and std dev of fraction of sellers.
            mode (str):         Seller selection mode ("Probabilistic" or "Random").
        """
        logging.debug(f"🔍 Seller mode being used: {self.seller_mode}")

        # Draw number of sellers
        sale_frac = self.rng.normal(F_sale[0], F_sale[1])

        # Ensure non-negative sellers
        n_sellers = max(0,round(sale_frac * len(self.parcels)))
        logging.debug(f"Assigning sellers: Expected fraction={sale_frac:.3f}, Total households={len(self.households)}, Target sellers={n_sellers}")

        # Select households who are eligible to sell
        owners = [hh for hh in self.households
                  if (hh.market_status == "Inactive" and
                  hh.moving_wait_time == 0)]
        # logging.debug(f"Eligible owners for selling: {len(owners)}")

        for hh in owners:
            if hh.moving_wait_time > 0:
                logging.warning(f"⚠️ Household {hh.unique_id} should NOT be eligible to sell! "
                                f"moving_wait_time={hh.moving_wait_time}, years_lived={years_lived:.1f}")


        if n_sellers == 0 or len(owners) == 0:
            logging.debug("No sellers assigned this step (n_sellers=0 or no eligible owners).")
            return []

        # Select properties for sale
        if self.seller_mode == "Random":
            # Select random "Inactive" households to become sellers
            # Avoid selecting households who have recently moved
            sellers = self.rng.choice(owners, n_sellers, replace=False)
            logging.debug(f"Randomly selected sellers: {len(sellers)}")

        elif self.seller_mode == "Probabilistic":
                # Compute probability of selling based on residence time
                sellers = []
                debug_data = []

                for hh in owners:
                    # Compute how long the household has lived in the house
                    years_lived = self.schedule.steps - hh.purchase_step
                    residence_time = hh.res_time_steps  # Expected residence time

                    # Compute probability of selling (logistic function)
                    # Slope of the curve for function transitions from 0% probability to 100% probability
                    # (Gradual: -0.2, Moderate: -0.5, Sharp: -1.0)
                    k = -0.5
                    probability_to_sell = 1 / (1 + np.exp(k * (years_lived - residence_time)))
                    
                    debug_data.append((hh.unique_id, years_lived, residence_time, probability_to_sell))

                    # Draw a random number, sell if below probability threshold
                    if self.rng.uniform(0, 1) < probability_to_sell:
                        sellers.append(hh)

                # Ensure we select exactly `n_sellers`
                if len(sellers) > n_sellers:
                    sellers = self.rng.choice(sellers, n_sellers, replace=False)

        else:
            raise ValueError("Invalid mode. Use 'Random' or 'Probabilistic'.")

        # Change status of selected sellers
        for hh in sellers:
            hh.market_status = "Seller"

        logging.debug(f"New sellers assigned this step: {len(sellers)}.")

        return sellers
    
    def create_new_buyers(self, F_buyer):
        """Create new buyer agents using group-based income sampling."""
        buy_frac = self.rng.normal(F_buyer[0], F_buyer[1])

        if self.schedule.steps == 0:
            n_buyers = round(buy_frac * len(self.parcels))
        else:
            n_buyers = round(self.new_buyer_coef * buy_frac * len(self.parcels))

        if n_buyers <= 0:
            logging.info("No new buyers entering this step.")
            return

        # Safety check: make sure income bounds are available
        if not hasattr(self, "income_group_bounds") or not self.income_group_bounds:
            self.calculate_income_distribution()


        # Assign income groups randomly to new buyers
        income_groups = self.rng.choice(range(self.n_income_groups), size=n_buyers)

        new_buyers = []
        for i in range(n_buyers):
            group = income_groups[i] + 1  # 1-indexed
            F_income = F_INCOME_BY_GROUP[group]

            # Determine income bounds based on update flag
            income_low, income_high = self.get_income_bounds_for_group(group)

            # Sample income from uniform distribution within group bounds
            income = self.rng.uniform(income_low, income_high)
            # Alternative: self.rng.beta(2, 2) if you want more central values

            # Create buyer household
            hh = Household(
                model=self,
                income=income,
                F_income=F_income,
                income_group=group,
                price_margin_bounds=self.price_margin_bounds
            )
            hh.market_status = "Buyer"
            hh.budget = int(F_income * income * self.mortgage_years)
            hh.update_search_budget()

            self.schedule.add(hh)
            self.households.append(hh)

            if self.update_income:
                self.calculate_income_distribution()

            if hh.income <= 100 or hh.budget <= 100:
                logging.warning(f"⚠️ LOW Income/Budget | Group: {hh.income_group} | Income: {hh.income:.2f} | Budget: {hh.budget}")


    def register_transaction(self, prop, seller_id, buyer_id,
                         p_ask, p_bid, p_trans, highest_bid):
        """Register trade transaction and update property price.

        Args:
            prop            : Parcel object that was traded
            seller_id       : ID of selling household
            buyer_id        : ID of buying household
            p_trans         : Price for which property was sold
            p_bid           : Buyer's original bid price
            p_ask           : Seller's original ask price
        """

        # Save ask, bid, and final transaction price per property
        self.transactions[prop] = {
            "Seller ID": seller_id,
            "Buyer ID": buyer_id,
            "P_ask": p_ask,
            "P_bid": p_bid,
            "P_trans": p_trans,
            "P_highest_bid": highest_bid,
            "P_floodprone": prop.d_floodprone,
            "P_NbS_distance": prop.distance_group,
            "P_listing_time": prop.listing_time,
            "P_exp_flood_loss" : prop.expected_flood_loss
        }

        if self.use_market_trends: 
            # Compute price difference (market trend signal)
            price_diff = (p_trans - p_ask) / p_ask

            # Store the transaction price difference in history
            self.market_trend_history.append(price_diff)

            # Compute rolling market trend over the last X steps
            if len(self.market_trend_history) >= self.market_trend_window:
                rolling_trend = np.mean(self.market_trend_history[-self.market_trend_window:])
            else:
                rolling_trend = np.mean(self.market_trend_history) if self.market_trend_history else 0

            # Store the rolling trend
            self.current_market_trend = rolling_trend

            # Debugging logs
            # logging.debug(f"Transaction: Property {prop.unique_id} | P_ask: {p_ask}, P_trans: {p_trans}, Price Diff: {price_diff:.2%}")
            logging.debug(f"Market Trend Rolling (Last {self.market_trend_window} steps): {rolling_trend:.2%}")

        # Update the property’s last transaction price
        prop.last_transaction_price = p_trans


    def update_market_trend(self):
        """Updates market trend based on recent transactions using a rolling window."""

        # Ensure we have enough data to estimate a trend
        if len(self.market_trend_history) < self.market_trend_window:
                self.market_trend = 0  # Not enough data yet
                return

        # Select only the last `trend_window` transactions
        recent_transactions = self.market_trend_history[-self.market_trend_window:]

        # Compute average price change (P_trans / P_ask - 1)
        price_differences = [(t["P_trans"] / t["P_ask"]) - 1 for t in recent_transactions]

        # Compute rolling market trend (mean of differences)
        self.market_trend = np.mean(price_differences)

        # Log detailed market trend changes
        if abs(self.market_trend) > 0.05:  # 5% change is significant
            logging.info(f"⚠️ Market trend fluctuation detected! Change: {self.market_trend:.2%}")
        elif abs(self.market_trend) > 0.02:
            logging.info(f"📈 Market trend is shifting: {self.market_trend:.2%}")
        else:
            logging.info(f"📉 Market trend updated: {self.market_trend:.3%} change in price margins.")



    def step(self, run_number):
        """Defines a single RHEA Model timestep. """

        # Select new sellers from current inactive property owners
        self.assign_sellers(self.F_sale)

        # Log number of sellers
        total_sellers = sum(1 for hh in self.households if hh.market_status == "Seller")

        # Store properties for sale
        self.props_for_sale = [hh.property for hh in self.households if hh.market_status == "Seller"]

        # Add new buyers
        self.create_new_buyers(self.F_buyer)

        # Record income group bounds if update_income is True
        if self.update_income:
            self.record_income_group_bounds(self.schedule.steps, run_number)

        # Update demand/supply ratio
        total_buyers = sum(1 for hh in self.households if hh.market_status == "Buyer")
        self.demand_supply_ratio = total_buyers / total_sellers if total_sellers else 0

        logging.debug(f"Total sellers: {total_sellers}. Total buyers: {total_buyers}.")

        # Model step execution (staged schedule)
        self.transactions = {}  # Clear transaction history
        self.schedule.step()

        # Log unsuccessful buyers/sellers
        failed_buyers = sum(1 for hh in self.households if hh.market_status == "Buyer")
        failed_sellers = sum(1 for hh in self.households if hh.market_status == "Seller")
        logging.debug(f"Unsuccessful buyers: {failed_buyers}. Unsuccessful sellers: {failed_sellers}.")

        # Update parcel age at end of year
        if self.schedule.steps % self.kY == 0:
            self.update_parcel_age()

        # Update income distribution only if dynamic update is enabled
        if self.update_income:
            self.calculate_income_distribution()

        # Collect income group data (plotting + stats)
        self.collect_income_group_distribution(self.schedule.steps, run_number)

        # Collect Mesa model/agent data
        self.datacollector.collect(self)

        print()  # Visual step separator for terminal

def log_model_parameters(model_kwargs):
    logging.info("=" * 40)
    logging.info("MODEL PARAMETERS")
    logging.info("=" * 40)
    for attr, value in model_kwargs.items():
        logging.info(f"{attr}: {value}")
    logging.info("=" * 40)

