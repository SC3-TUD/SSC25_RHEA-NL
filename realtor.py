"""

@author: asli-mutlu (2024 & 2025)
@author: lizverbeek (2023)

Realtor class for the RHEA model. 

"""
import pandas as pd
import numpy as np
import statsmodels.api as sm
import logging
import os
import sys

from contextlib import contextmanager
from mesa import Agent
from parcel import Parcel

YEARS_TRANS_HIST = 2  # Number of years of market history used to update hedonic price function


@contextmanager
def suppress_stdout():
    """Suppress standard output from imported modules. """
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout


class Realtor(Agent):
    """Realtor agent class of the RHEA model."""

    def __init__(self, model):
        """Initialize realtor agent.

        Args:
            model       : RHEA_model containing the realtor agent
        """
        super().__init__(model.next_id(), model)
        self.model = model

        # self.current_market_condition = "Neutral"  # Default condition
        self.model_results = None  # To store the last fitted model results

        # Keep track of market history per timestep
        self.market_history = []
        self.history_count = 0


    def fit_price_model(self, min_window=4, max_window=10):
        """Dynamically adjusts rolling window for price model every timestep.

        Args:
            min_window (int): Minimum timesteps (default: 4 timesteps = 2 years).
            max_window (int): Maximum timesteps (default: 10 timesteps = 5 years).

        Returns:
            sm.OLS: Updated regression model or last significant model.
        """

        current_step = self.model.schedule.steps + 1 # Add 1. Step 0 is initialization.
        first_log = True  # Flag to log feature names and price range only once per step
        prev_transaction_count = 0  # To track if the market history is actually expanding

        for rolling_window in range(min_window, max_window + 1):  # Expand window only if needed
            transactions = {
                k: v for d in self.market_history[max(0, current_step - rolling_window):] for k, v in d.items()
            }

            transaction_count = len(transactions)

            # Stop early if market history is not increasing
            if transaction_count == prev_transaction_count:
                break

            prev_transaction_count = transaction_count  # Update last transaction count


            if transaction_count == 0:
                if rolling_window == max_window:
                    return None
                continue  # Expand window further

            # Prepare regression data
            Y = np.array([price["P_trans"] for price in transactions.values()])
            X_list = [prop.get_prop_chars() for prop in transactions.keys()]
            X_df = pd.DataFrame(X_list)

            if first_log:
                first_log = False  # Prevent duplicate logs

            # Ensure constant column is added correctly
            X_df = sm.add_constant(X_df, has_constant="add")

            # Run regression
            results = sm.OLS(np.log(Y.astype(float)), X_df.astype(float)).fit()

            # Stop expanding if significant regression is found
            if np.all(results.pvalues < 0.10):
                self.history_count = rolling_window
                self.model_results = results
                return results

        return self.model_results  # Use last known model instead of resetting



    def predict_prices(self, model_results, props):
        """Predict prices for given properties using the fitted model.

        Args:
            model_results (sm.OLS): The fitted regression model.
            props (list): List of property objects to estimate prices for.

        Returns:
            dict: Dictionary mapping properties to estimated prices.
        """

        if model_results is None:
            return {prop: prop.current_price for prop in props}

        # Prepare input features for price prediction
        X_list = [prop.get_prop_chars() for prop in props]
        X_df = pd.DataFrame(X_list)

        # Extract trained model features (always includes "const")
        trained_features = model_results.params.index.tolist()

        # Ensure "const" is present (should always be in trained_features)
        if "const" not in X_df.columns:
            X_df = sm.add_constant(X_df, has_constant="add")  # Always add constant at the beginning

    
        # Raise an error if any trained features (except "const") are missing
        missing_features = set(trained_features) - set(X_df.columns)
        if missing_features:
            raise ValueError(f"Missing critical features in prediction: {missing_features}. Check data consistency.")
        
        # Reorder columns to match trained model, setting missing ones to 0
        X_df = X_df.reindex(columns=trained_features, fill_value=0)


        # Predict prices
        log_prices = model_results.predict(X_df)
        prices = np.exp(log_prices)

        # Ensure no predictions below 100 and round to nearest 100
        return {prop: max(1e2, np.round(price, -2)) for prop, price in zip(props, prices)}

    def get_regression_coefs(self):
        """Get regression coefficients from the last fitted model.

        Returns:
            tuple: A tuple containing two lists - (names, values)
        """

        if self.model_results is None:
            return [], []

        names = self.model_results.params.index.tolist()
        values = self.model_results.params.tolist()
        return names, values
    
    def stage0(self):
        """First stage of Realtor timestep:
        1) Update price estimation regression coefficients
        2) Update prices for properties that are on sale
        """
        N_steps = int(YEARS_TRANS_HIST * self.model.kY) # Minimum steps needed. Initial prices in Step 1, 2, 3, 4.

        # Check if hedonic update is enabled AND if enough historical data exists
        if self.model.update_hedonics and self.model.schedule.steps >= N_steps:
            model_results = self.fit_price_model()
            new_prices = self.predict_prices(model_results, self.model.parcels)
        else:
            new_prices = {prop: prop.current_price for prop in self.model.parcels}

        # Update ask prices for all parcels
        for prop in self.model.parcels:
            prop.market_price = np.round(new_prices[prop],-2) # Realtor estimates market prices, round to the nearest thousand

    def stage1(self):
        pass

    def stage2(self):
        pass

    def stage3(self):
        pass
    
    def stage4(self):
        """Update market history by storing transaction records at each step."""
        # Append new transactions to history
        self.market_history.append(self.model.transactions)