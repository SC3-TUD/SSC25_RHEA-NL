# -*- coding: utf-8 -*-

"""

@author: asli-mutlu (2024 & 2025)
@author: lizverbeek (2023)

Parcel class for the RHEA model.
This class represents a parcel owned by a household agent in the RHEA model.
Parcels are characterized from spatial input data.

This file contains helper functions to get the parcel characteristics for
hedonic price analysis in the desired format for the specified price model.
"""

import numpy as np
import pandas as pd
import logging

from collections import Counter


# Define characteristics for KDE dataset
DATASET_CHARS = {
    "KDE": {
        "variables": ["AGE", "HOUSESIZE", "GARDENSIZE", "LOTSIZE", 
                      "QUALITY", "ROOMS", "FLOODPRONE", "TRANSACTION_PRICE", "PREDICTED_PRICE"],
        "squared": ["AGE"]  # Only squared variable
    }
}


class Parcel():
    """Parcel class of the RHEA model."""
    
    def __init__(self, model, parcel_chars):
        """Initialize a parcel object.

        Args:
            model           : RHEA_model containing the parcel
            parcel_chars    : Parcel characteristics read from input data
        """
        self.model = model
        self.N_sales = 0
        self.ask_price = None # Ensure ask_price is properly initialized
        self.market_price = None # Market price estimated by realtor
        self.last_transaction_price = None
        # self.min_acceptable_bid = None
        self.buyer_value = 0
        self.prop_chars = parcel_chars
        self.unique_id = parcel_chars["ID"]
        self.d_floodprone = parcel_chars.get("FLOODPRONE", 0)  # Ensure default is 0 if missing
        # logging.debug(f"Parcel Flood-prone indicator (d_floodprone): {self.d_floodprone}")
        self.listing_time = None

        # Load parcel characteristics from dataset definition
        dataset_name = model.dataset_name.split('_')[0]  
        if dataset_name not in DATASET_CHARS:
            raise ValueError("Invalid dataset. Please specify 'KDE'.")

        self.dataset_name = dataset_name
        self.load_parcel_characteristics(parcel_chars)


    def load_parcel_characteristics(self, parcel_chars):
        """Load and assign parcel characteristics."""
        chars = DATASET_CHARS[self.dataset_name]["variables"]
        self.parcel_characteristics = {char: parcel_chars.get(char) for char in chars}

        # Store separate price attributes
        self.transaction_price = parcel_chars.get("TRANSACTION_PRICE")
        self.predicted_price = parcel_chars.get("PREDICTED_PRICE")

        # Set initial price
        self.initial_price = self.transaction_price if self.transaction_price is not None else self.predicted_price
        self.initial_price = np.round(self.initial_price,-2)

    def assign_NbS_distance_group(self):
        """Assigns distance-to-NbS group for flood-prone parcels based on distance_group_df."""

        # Ensure every parcel has a default value, even if not flood-prone
        self.distance_group = None
        self.distance_range = None
        self.NbS_coefficient = None
        
        # Load distance group data from the model
        distance_groups = self.model.distance_groups_df

        # Only assign to flood-prone parcels
        if self.d_floodprone == 1:

            # Assign distance groups probabilistically
            cumulative_ratio = 0
            random_draw = self.model.rng.uniform(0, 1)  # Draw a random number between 0 and 1

            for _, row in distance_groups.iterrows():
                cumulative_ratio += row["Ratio"]

                if random_draw <= cumulative_ratio:
                    self.distance_group = row["Distance Group"]  # Assign group number
                    self.distance_range = row["Distance"]  # Assign readable range (e.g., "0-250m")
                    self.NbS_coefficient = row["Coefficient"]  # Assign hedonic coefficient
                    return  # Stop once a group is assigned
        
            # Default case: If no group was assigned, assign the last group
            self.distance_group = distance_groups.iloc[-1]["Distance Group"]
            self.distance_range = distance_groups.iloc[-1]["Distance"]
            self.NbS_coefficient = distance_groups.iloc[-1]["Coefficient"]

        else:
            # Custom group for non-flood-prone parcels
            self.distance_group = 99
            self.distance_range = "> 2000m"
            self.NbS_coefficient = distance_groups.iloc[-1]["Coefficient"]/2  # Minimal effect on price)

    
    def get_prop_chars(self):
        """Retrieve property characteristics for use in hedonic analysis."""
        chars = DATASET_CHARS[self.dataset_name]["variables"]
        squared_vars = DATASET_CHARS[self.dataset_name]["squared"]

        # **Exclude dependent variables**
        exclude_vars = {"TRANSACTION_PRICE", "PREDICTED_PRICE"}  
        prop_chars = {
            char: self.parcel_characteristics[char]
            for char in chars if char in self.parcel_characteristics and char not in exclude_vars
        }

        # Compute squared terms dynamically
        for var in squared_vars:
            if var in prop_chars:
                prop_chars[var + "_2"] = prop_chars[var] ** 2

        # ✅ Check for NaN values before returning
        if any(pd.isna(list(prop_chars.values()))):
            logging.warning(f"⚠️ NaN values detected in prop_chars: {prop_chars}")

        # logging.debug(f"\nProp chars: {prop_chars}")
        return prop_chars


    @property
    def current_price(self):
        """Return last transaction price if available, otherwise initial price."""
        return self.last_transaction_price if self.last_transaction_price is not None else self.initial_price
    