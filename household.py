# -*- coding: utf-8 -*-

"""

@author: asli-mutlu (2024 & 2025)
@author: lizverbeek (2023)

Household class of the RHEA model, based on the Agent class of the MESA library.
This class contains the "stages" for the MESA StagedActivation scheduler for
a household agent.

The Household class contains the following helper functions:
    - set_income()          : Draw household income from given income distribution

    For buyers:
    - compute_utility()     : Compute utility for given properties
    - get_affordable()      : Select properties within household budget range
    - find_best_props()     : Select best properties to bid on
    - place_bid()           : Determine bid price from property ask price

    For sellers:
    - negotiation()         : Trade negotiation process
    - transfer_property()   : Change property ownership from seller to buyer

"""

import math
import bisect
import numpy as np
import logging

from itertools import islice

from scipy.stats import truncnorm

from mesa import Agent

class Household(Agent):
    """Household agent class of the RHEA model. """

    def __init__(self, model, income, F_income, income_group, price_margin_bounds):
        """Initialize a household agent.

        Args:
            model (Model)              : Reference to the model instance
            income (float)             : Annual household income
            F_income (float)           : Fraction of income spent on housing
            income_group (int)         : Income group (1 = lowest)
            price_margin_bounds (tuple): Range for base bid/ask margin (±%)
        """


        super().__init__(model.next_id(), model)

        # -------------------- Financial Attributes -------------------- #
        self.income = income
        self.F_income = F_income
        self.income_group = income_group
        self.budget = int(F_income * income * model.mortgage_years)
        self.search_budget = 0  # Will be updated later

        if price_margin_bounds == (0.0, 0.0):
            self.base_price_margin = 0.0
        else:
            self.base_price_margin = np.round(model.rng.uniform(*price_margin_bounds), 3)

        self.price_margin = self.base_price_margin

        # -------------------- Market & Property -------------------- #
        self.property = None
        self.ask_price = None
        self.market_status = "Inactive"
        self.n_tr_nosuccess = 0  # Count of unsuccessful transactions
        self.moving_wait_time = 0
        self.bids_placed = {}

        # ---------------- Model-Wide Constants (Accessed) ---------------- #
        self.listing_time_discount = self.model.listing_time_discount
        self.flood_damage = self.model.flood_damage
        self.flood_probability_scenario = self.model.flood_probability_scenario
        self.min_acceptable_bid_ratio = self.model.min_acceptable_bid_ratio

        # -------------------- Residence Time -------------------- #
        mean, std = self.model.res_time_years_avg, self.model.res_time_years_sd
        min_years = self.model.not_moving_years
        max_years = self.model.years

        # Sample and clip to acceptable range
        years = np.round(self.model.rng_init.normal(mean, std))
        self.res_time_years = min(max(years, min_years), max_years)
        self.res_time_steps = self.res_time_years * self.model.kY

        # Set purchase step (backdate at initialization)
        if self.model.schedule.steps == 0:
            self.purchase_step = -np.round(self.model.rng.uniform(0, self.res_time_steps))
        else:
            self.purchase_step = self.model.schedule.steps

        # -------------------- NbS Preferences -------------------- #
        if self.model.NbS_mode == "distance_based":
            self.NbS_prefs = {
                row["Distance Group"]: row["Coefficient"]
                for _, row in self.model.distance_groups_df.iterrows()
            }
        elif self.model.NbS_mode == "uniform":
            self.NbS_prefs = np.round(self.model.rng_init.normal(*self.model.NbS_prefs_uniform), 3)
        else:
            raise ValueError("Invalid NbS_mode. Choose 'distance_based' or 'uniform'.")

        # -------------------- Risk Perception (RP BIAS) -------------------- #
        if self.model.use_RP_bias:
            if self.model.RP_bias_distribution == "Normal":
                self.RP_bias = self.model.rng_init.normal(*self.model.RP_bias_normal)
            elif self.model.RP_bias_distribution == "Beta":
                self.RP_bias = self.model.rng_init.beta(*self.model.RP_bias_beta)
            else:
                raise ValueError("Invalid RP_bias_distribution. Choose 'Normal' or 'Beta'.")
        else:
            self.RP_bias = 0

        self.RP_bias = np.clip(self.RP_bias, 0, 1)

        # -------------------- Perceived Flood Probability -------------------- #
        self.set_perceived_FP()  # Based on RP bias and residence time


    def update_search_budget(self):
        """Update household's search budget based on their price margin."""
        
        # Ensure price_margin is defined, raise error if not
        if not hasattr(self, "price_margin"):
            raise ValueError(f"Household {self.unique_id} does not have a 'price_margin' attribute.")

        # Calculate new search budget based on the maximum price margin
        self.search_budget = np.round((self.budget / (1 + self.price_margin)), -2)

        # logging.debug(f"[SEARCH BUDGET UPDATE] Household {self.unique_id} | "
        #               f"Price Margin: {self.price_margin:.3f} | "
        #               f"New Search Budget: {self.search_budget}")     


    def get_affordable(self, properties, lower_limit=True):
        """Get affordable properties based on household search budget.

        Args:
            properties (list): List of available properties
            lower_limit (Boolean): If TRUE, select properties above lower limit
        Returns:
            props_afford_list (list): List of properties within search budget range
        """

        # Raise ValueError if search budget is not correctly defined
        if self.search_budget == 0:
            raise ValueError(
                f"Search budget is zero for household {self.unique_id} | "
                f"Market status: {self.market_status} | "
                f"Income: {self.income} | "
                f"Initial budget: {self.budget}"
            )
        
        # Check if ask price determined correctly
        for prop in properties:
            if prop.ask_price == None:
                raise ValueError("Ask price not provided. Ensure seller sets the ask price correctly.")

        if lower_limit:
            # Filter properties based on effective price and budget
            props_afford = filter(lambda prop: self.model.lower_bid_limit <= prop.ask_price / self.search_budget <= 1, properties)

        else:
            # Compare property prices only to household search budget
            props_afford = filter(lambda prop: prop.ask_price <= self.search_budget, properties)

        # Convert filtered objects to list
        props_afford_list = list(props_afford)
        
        return props_afford_list
    
    def set_perceived_FP(self):
        """Calculate buyer household's perceived flood probability over their residence time."""

        # Check flood probability validity
        p_flood = self.model.flood_probability_scenario
        if not (0 <= p_flood <= 1):
            raise ValueError("Flood probability scenario must be between 0 and 1.")

        # Check residence time validity
        if self.res_time_years <= 0:
            raise ValueError("Residence time must be positive.")

        # Objective flood probability over residence time (no bias)
        self.objective_FP = np.round((1 - (1 - p_flood) ** self.res_time_years), 3)

        # Apply RP bias if enabled
        if self.model.use_RP_bias:
            perceived_FP = self.objective_FP * (1 - self.RP_bias)
        else:
            perceived_FP = self.objective_FP

        # Clip to [0, 1] and round for stability
        self.perceived_FP = np.round(np.clip(perceived_FP, 0, 1), 3)
            

        # logging.debug(
        #     f"\nFlood probability per year (model): {self.model.flood_probability_scenario}, "
        #     f"\nResidence time: {self.res_time_years}, "
        #     f"\nBuyer cumulative flood probability over residence time: {self.perceived_FP}"
        # )


    def compute_utility(self, properties, method):
        """Compute the utility of the specified properties.

        Args:
            properties (list)    : Properties to compute utility for
            method (string)      : Method for utility estimation.
                                   Options:
                                   "EU_v1_Dutch" = Expected Utility with no NbS
                                   "EU_v1_Dutch_Env" = Expected Utility with NbS
        Returns:
            dict: Dictionary mapping properties to their expected utilities.                      
        """
        # Retrieve utility method from the model
        method = self.model.buyer_util_method

        # Validate method
        valid_methods = ["EU_v1_Dutch", "EU_v1_Dutch_Env"]
        if method not in valid_methods:
            raise ValueError(f"Invalid utility method '{method}'. Choose from {valid_methods}.")

        # Extract property attributes
        h_price = np.array([prop.ask_price for prop in properties])
        # flood_probs = np.array([prop.get_perceived_FP() for prop in properties])
        d_floodprone = np.array([prop.d_floodprone for prop in properties])
        h_listing_time = np.array([prop.listing_time for prop in properties])

        # Default NbS influence is 0 (no impact)
        NbS_influence = np.zeros_like(h_price)

        # Adjust prices for NbS if applicable
        if method == "EU_v1_Dutch_Env" and self.flood_probability_scenario == 0.004:
            if self.model.NbS_mode == "distance_based":
                # Assign NbS influence based on distance group for flood-prone properties
                NbS_influence = np.array([
                    self.NbS_prefs.get(prop.distance_group, 0) if prop.d_floodprone == 1 else 0
                    for prop in properties
                ])
            elif self.model.NbS_mode == "uniform":
                # Assign uniform NbS preference for flood-prone properties
                NbS_influence[d_floodprone == 1] = self.NbS_prefs

            adjusted_h_price = h_price * (1 + NbS_influence)  # Adjust price for flood-prone houses if NbS is active
        else:
            adjusted_h_price = h_price  # No NbS adjustment for regular EU model

        # Compute flood damage cost
        flood_discount = self.flood_damage * d_floodprone * adjusted_h_price

        # Compute value with and without flood occurrence
        value_loss = adjusted_h_price - flood_discount
        value_gain = adjusted_h_price

        # Adjust flood probability based on RP_bias only if enabled
        prop_flood_prob = self.perceived_FP * d_floodprone

        # Log if any adjustments clipped the probability
        if np.any(prop_flood_prob > 1):
            logging.warning(f"⚠️ Property flood probability exceeded 1 for some properties. Clipping to 1.")

        if np.any(prop_flood_prob < 0):
            logging.warning(f"⚠️ Property flood probability below 0 for some properties. Clipping to 0.")


        # # Compute expected utility
        # EU = flood_probs * value_loss + (1 - flood_probs) * value_gain

        # Compute expected utility
        EU = prop_flood_prob * value_loss + (1 - prop_flood_prob) * value_gain

        # Store flood discount in property (for transactions)
        for i, prop in enumerate(properties):
            prop.expected_flood_loss = prop_flood_prob[i] * value_loss[i]


        # Apply listing time discount (linear or logarithmic scaling)
        listing_discount = np.clip(np.log(1 + h_listing_time) * self.listing_time_discount, 0, 0.15)  # Max 15% reduction
        # listing_discount  = np.clip(h_listing_time * self.listing_time_discount,0,0.10) # Max 10% reduction
        EU *= (1 - listing_discount)

        # Store results in dictionary
        utilities_dict = {prop: np.round(EU[i], -2) for i, prop in enumerate(properties)}
        
        return utilities_dict

    def find_best_props(self, properties):
        """From specified list, find and return the best properties based on utilities.

        Args:
            properties (list): List of properties to choose from
        Returns:
            properties_dict_sorted (dict): Properties sorted by descending utility, limited to a maximum count,
                                    with the highest utility normalized to 100.
        """
        if len(properties) == 0:
            return {}

        # Compute and normalize utility utilities
        utilities_dict = self.compute_utility(properties, self.model.buyer_util_method)

        # Set the bid sample size
        max_bid_sample = 5
        min_fit = 0

        # Get the properties and utilities, i.e., weights
        properties = list(utilities_dict.keys())
        weights = np.array(list(utilities_dict.values()), dtype=np.float64)
        weights[weights < min_fit] *= 0.

        # Normalization and using the weights as probabilities
        if sum(weights) > 0:
            if isinstance(weights, np.ndarray):
                weights /= sum(weights)
            else:
                weights = [1.]
            # Randomly select properties based on probability of each property being chosen is determined by its weight
            properties_chosen = np.random.choice(properties, size=min(max_bid_sample, len(properties), len(weights[weights > 0])), replace=False, p=weights)
            properties_dict = {prop: utilities_dict[prop] for prop in properties_chosen}
            # Sort the dictionary by descending utilities
            properties_dict_sorted = dict(sorted(properties_dict.items(), key=lambda item: item[1], reverse=True))
            return properties_dict_sorted
        else:
            return {}

        
    def set_bid_margin(self, market_trend):
        """Adjust bid margins based on market trends & past failures."""
    
        self.price_margin = self.base_price_margin  # Store previous margin for logging
        trend_description = "NO TREND"  # Initialize to avoid UnboundLocalError

        if self.model.use_market_trends:  # Dynamic Strategy

            # (Global) Market trend influence on bidding behavior
            if market_trend > 0:  # HOT MARKET → Buyers bid more aggressively
                self.price_margin += min(market_trend * self.model.buyer_market_trend_sensitivity, 0.02)  # Max +2%
                trend_description = "HOT MARKET (↑) - Increasing bid margin"
            elif market_trend < 0:  # COLD MARKET → Buyers bid conservatively
                self.price_margin -= min(abs(market_trend) * self.model.buyer_market_trend_sensitivity, 0.02)  # Max -2%
                trend_description = "COLD MARKET (↓) - Reducing bid margin"
            else:
                trend_description = "NEUTRAL MARKET (↔) - No bid adjustment"


        # Adjust based on unsuccessful trade attempts (desperation factor)
        if self.n_tr_nosuccess > 0:
            decay_rate = 0.5
            failure_adjustment = (1 - np.exp(-decay_rate * self.n_tr_nosuccess)) * self.model.failure_adjustment
            # failure_adjustment = min(self.n_tr_nosuccess * self.model.failure_adjustment, 
            #                          self.model.max_failure_adjustment)  # Max +5% extra bid
            self.price_margin += failure_adjustment
            trend_description += f" | Past failures → Increasing bid by {failure_adjustment:.2%}"

        # Ensure bid margin stays within limits
        self.price_margin = np.clip(self.price_margin, -0.10, 0.10)  # -10% to +10%
    

    def place_bid(self, utility, normalized_utility):
        """ Determine the bid price based on the property's utility, market trends, and past failures.

        Args:
            utility (float): The computed utility value of the property.
            normalized_utility (float): Normalized utility score (0 to 1) for adjusting bid margins.

        Returns:
            bid (float): The final bid price.
        """

        # Get the global bid margin set by set_bid_margin()
        bid_margin = self.price_margin # Global bid margin from market trends & failures

        # Adjust for property-specific (local) effects.
        # Calculate the price offset based on the normalized utility
        price_offset = normalized_utility
        if bid_margin > 0:
            adjusted_margin = bid_margin * price_offset
        
        else:
            adjusted_margin = bid_margin * (2 - price_offset)
        
        # Place bid based on the adjusted margin
        bid = np.round((utility * (1 + adjusted_margin)), -2)

        return bid
    
    def remaining_mortgage(self):
        """Calculate the remaining mortgage debt after the household's residence time.
        Supports both standard and zero-interest mortgage calculations.
        """

        # Get the purchase (last_transaction_price) of the property
        remaining_debt = np.round(self.property.current_price, -2)  
        logging.debug(f"Initial remaining debt (rounded): {remaining_debt}")

        # Mortgage parameters
        n_months = self.model.mortgage_years * 12  # Total loan period in months
        r = self.model.mortgage_interest_monthly   # Monthly interest rate

        logging.debug(f"Mortgage parameters: n_months={n_months}, monthly_interest_rate={r:.6f}")

        # Monthly mortgage payment calculation
        if r > 0:
            monthly_payment = remaining_debt * (r * (1 + r) ** n_months) / ((1 + r) ** n_months - 1)
            logging.debug(f"Monthly mortgage payment (annuity): {monthly_payment:.2f}")
        else:  # Handle zero-interest case (linear repayment)
            monthly_payment = remaining_debt / n_months  
            logging.debug(f"Monthly mortgage payment (linear): {monthly_payment:.2f}")

        # Determine how long the household has lived in the house
        years_lived = (self.model.schedule.steps - self.purchase_step) / self.model.kY  # Convert timesteps to years
        res_time_months = int(years_lived * 12)  # Convert years to months

        logging.debug(f"Household residence time: {years_lived:.2f} years ({res_time_months} months)")

        # Compute remaining mortgage debt
        if res_time_months > 0:
            if r > 0:
                # Standard annuity mortgage formula
                remaining_debt = remaining_debt * ((1 + r) ** res_time_months) - (
                    (monthly_payment * ((1 + r) ** res_time_months - 1)) / r
                )
                logging.debug(f"Remaining debt after annuity calculation: {remaining_debt:.2f}")
            else:
                # Zero-interest case: Linear repayment
                remaining_debt = np.round(max(0, remaining_debt - (monthly_payment * res_time_months)), -2)
                logging.debug(f"Remaining debt after linear repayment: {remaining_debt}")

        # Ensure no negative debt due to rounding errors
        remaining_debt = max(0, remaining_debt)
        logging.debug(f"Final remaining debt (after rounding and validation): {remaining_debt}")

        return remaining_debt

    def seller_min_acceptable_bid(self):
        """Determine the minimum price a seller is willing to accept."""
        if self.model.use_mortgage_debt:
            self.min_acceptable_bid = self.remaining_mortgage()
        else:
            self.min_acceptable_bid = np.round(self.property.current_price * self.min_acceptable_bid_ratio, -2)
        
        return self.min_acceptable_bid

    def review_market_and_adjust_margin(self, market_trend):
        """Adjust ask price and negotiation flexibility based on market trends and past failures.
        Args:
            market_price (float): The estimated market price from the realtor.

        Returns:
            float: The adjusted ask price.
        """
        self.price_margin = self.base_price_margin  # Store for logging
        trend_description = "NO TREND"  # Initialize to avoid UnboundLocalError

        if self.model.use_market_trends:  # Dynamic Strategy
            market_trend = self.model.current_market_trend

            # Market Trend Influence (0.05lara bi bak!!!)
            if market_trend > 0:  # HOT MARKET → Sellers increase price
                self.price_margin = min(market_trend * self.model.seller_market_trend_sensitivity, 0.05)  # Max +5%
                trend_description = "HOT MARKET (↑) - Increasing ask price"
            elif market_trend < 0:  # COLD MARKET → Sellers decrease price
                self.price_margin = max(market_trend * self.model.seller_market_trend_sensitivity, -0.05)  # Max -5%
                trend_description = "COLD MARKET (↓) - Reducing ask price"
            else:  # NEUTRAL MARKET
                trend_description = "NEUTRAL MARKET (↔) - No change"

        # Adjust based on unsuccessful trade attempts
        if self.n_tr_nosuccess > 0:
            decay_rate = 0.5
            failure_adjustment = (1 - np.exp(-decay_rate * self.n_tr_nosuccess)) * self.model.failure_adjustment
            self.price_margin -= failure_adjustment
            trend_description += f" | Past failures → Decreasing ask price by {failure_adjustment:.2%}"

    def find_highest_bidder(self):
        # Get highest bid and bidder, register others as unsuccessful
        self.highest_bidder = max(self.bids_received,
                                key=self.bids_received.get)
        self.highest_bid = self.bids_received.pop(self.highest_bidder)
        return (self.highest_bidder, self.highest_bid)
    

    def negotiation(self, bids, highest_bid):

        """Ensure property is sold only once and only to bidders who meet or exceed the ask price."""

        bids_sorted = dict(sorted(bids.items(), key=lambda x: x[1], reverse=True))

        if not bids_sorted:
            # If no bids are received, increment the unsuccessful trade count
            self.n_tr_nosuccess += 1
            return

        property_sold = False

        # Get the list of sorted bids and corresponding buyers
        for index, (buyer, bid) in enumerate(bids_sorted.items(), start=1):

            # Buyer shouldn't have a property and seller should
            if buyer.property is None and self.property is not None:

                # Check if the bid is above a certain threshold
                if bid >= self.negotiation_threshold:

                    # Check if buyer has a higher preferred property
                    for prop, utility in buyer.desired_props.items():
                        # Check if the property still listed in the market and the owner has bids
                        if prop.owner.market_status == "Seller" and prop.owner.bids_received:
                            # Get the highest bid and bidder on the alternative property
                            highest_bidder, highest_bid = prop.owner.find_highest_bidder()
                            # Check if this buyer prefers this property more than the others in the desired property list and bid price exceeds a certain threshold
                            # Check if the buyer is the highest bidder in other more preferred properties
                            # Gets the buyer who is the highest bidder in the most desired property
                            # if highest_bidder == buyer and utility > buyer.desired_props[self.property] and highest_bid >= prop.owner.ask_price:
                            if highest_bidder == buyer and utility > buyer.desired_props[self.property]:
                                prop.owner.register_transaction(buyer, highest_bid, highest_bid)
                                # Reset n_tr_nosuccess if transaction occurs
                                prop.owner.n_tr_nosuccess = 0
                                break
                            else:
                                # If the buyer does not have a higher preferred property
                                self.register_transaction(buyer, bid, highest_bid)
                                # Reset n_tr_nosuccess if transaction occurs
                                self.n_tr_nosuccess = 0
                                property_sold = True
                                break

                # If a bid is reached that returns false then break 
                else:
                    # print(f"The bid(s) doesn't meet the minimum acceptable bid {self.ask_price * (1 + self.price_margin)}")
                    break

        if property_sold:
            # Successful attempt for seller
            self.n_tr_nosuccess = 0
        else:
            # Unsuccessful attempt for seller
            self.n_tr_nosuccess += 1

    def register_transaction(self, buyer, bid, highest_bid):
        self.model.register_transaction(self.property,
                                    self.unique_id,
                                    buyer.unique_id,
                                    self.ask_price,
                                    bid,
                                    bid,
                                    highest_bid)
        self.transfer_property(buyer, self.property)

    def transfer_property(self, buyer, prop):
        """Transfer a property from the current owner (self) to a buyer.

        Args:
            buyer (Household)   : Buyer to transfer property to
            prop (Parcel)       : Parcel object to transfer
        """

        # Transfer house to new owner
        prop.N_sales += 1
        prop.owner = buyer
        prop.ask_price = None
        buyer.property = prop
        self.property = None
        self.n_tr_nosuccess = 0 # asli, but probably not necessary
        self.ask_price = None

        # Reset buyers trade attributes and change market status
        buyer.desired_props.clear() 
        buyer.bids_placed = {}

        buyer.n_tr_nosuccess = 0
        buyer.market_status = "Inactive"
        buyer.moving_wait_time = self.model.not_moving_steps
        buyer.purchase_step = self.model.schedule.steps

        # Sellers leave town with 70% probability, otherwise become buyers
        if self.model.rng.random() < self.model.F_leaving:
            self.model.remove_household(self)
        else:
            self.market_status = "Buyer"
            # If seller stays: reset seller trade attributes
            self.n_tr_nosuccess = 0
            del self.ask_price 
            self.bids_received = {}


    def stage0(self):
        pass

    def stage1(self):
        """First stage of household step
        All households (Inactive):
            1) Decrease moving wait time 
        Sellers: 
            2) Determine minimum acceptable ask price (fixed threshold (%) or remaining mortgage)
            3) Get market information and adjust negotiation margins
            4) Set ask price based on Realtor's market price and agent's negotiation margins
            5) Update properties listing time
            6) Initialize bid dictionary
        """
        # Check if household has recently moved and has to wait for new trade
        if self.moving_wait_time > 0:
            self.moving_wait_time -= 1

        if self.market_status == "Seller":
            self.seller_min_acceptable_bid()
            
            # Adjust price margins for negoatiation dynamically based on the market trends
            self.review_market_and_adjust_margin(self.model.current_market_trend)

            # Determine the ask price based on market expectations
            if self.price_margin == 0.0:
                self.ask_price = self.property.market_price
                self.negotiation_threshold = self.ask_price
            elif self.price_margin > 0:  
                # Seller has positive market expectations or no urgency to sell
                self.ask_price = max(np.round(self.property.market_price * (1 + self.price_margin), -2), self.min_acceptable_bid)
                self.negotiation_threshold = np.round(max(self.property.market_price, self.min_acceptable_bid), -2)
            else:  
                # Seller has negative market expectations or urgency to sell
                self.ask_price = max(self.property.market_price, self.min_acceptable_bid)
                self.negotiation_threshold = np.round(self.ask_price * (1 + self.price_margin), -2) 

            # Assign ask price to the property
            self.property.ask_price = self.ask_price

            # Update the listing time based on number of unsuccessful transactions
            self.property.listing_time = self.n_tr_nosuccess

            # Initialize bid dictionary
            self.bids_received = {}

            logging.debug(f"Seller {self.unique_id} - Final Ask Price: {self.property.ask_price}, Market Price: {self.property.market_price}, "
                        f"Price Margin: {self.price_margin:.3f}, Negotiation Threshold: {self.negotiation_threshold:.3f}, Min Acceptable: {self.min_acceptable_bid}, "
                        f"N_Failures: {self.n_tr_nosuccess}, Market Trend: {self.model.current_market_trend:.3%}")

    def stage2(self):
        """Second stage of household step:
        Buyers:
            1) Update bid margin
            2) Update search budget
            3) Select affordable properties
            4) Select desired property (highest utility) from subset of
                available properties
            5) Place bid
        """
        
        if self.market_status == "Buyer":

            # Update bid margin based on market and past trading experience
            self.set_bid_margin(self.model.current_market_trend)

            # Update search budget
            self.update_search_budget()

            # Get affordable properties within budget
            props = self.get_affordable(self.model.props_for_sale)
            
            # Check if there are any properties to bid on
            if props:
                # Get random subset of affordable properties
                if len(props) > self.model.market_subset:
                    props = self.model.rng.choice(props, self.model.market_subset,
                                                  replace=False)
                
                # Compute utilities and find the best properties
                self.desired_props = self.find_best_props(props)

                # Check if the dictionary is not empty
                if self.desired_props:
                    # Normalize utilities of desired props for weighted bidding
                    min_val = min(self.desired_props.values())
                    max_val = max(self.desired_props.values())

                    for desired_prop, utility in self.desired_props.items():
                        # Normalize utility (avoid division by zero)
                        if max_val != min_val:
                            normalized_utility = (utility - min_val) / (max_val - min_val)
                        else:
                            normalized_utility = 1  # Assign default value if utilities are identical

                        # Compute the bid
                        bid = self.place_bid(utility, normalized_utility)

                        # Place the bid
                        desired_prop.owner.bids_received[self] = bid
                        self.bids_placed[desired_prop.owner] = bid

                        # Debugging logs
                        logging.debug(f"[STAGE 2] Buyer {self.unique_id} | S_Budget: {self.search_budget} | Property {desired_prop.unique_id}| Ask: {desired_prop.ask_price} | N_Failure: {self.n_tr_nosuccess} | "
                                    f"Bid: {bid} | Market Trend: {self.model.current_market_trend:.2%} | "
                                    f"Base (Global) Margin: {self.base_price_margin:.3f} | Adjusted (Global) Margin: {self.price_margin:.3f} | "
                                    f"Normalized Utility: {normalized_utility:.3f}")


    def stage3(self):
        """Third stage of household step:
            1) Check if any bids received (seller)
            2) Select highest bid (seller)
            3) Start negotiation process (seller --> buyer)
        """

        if self.market_status == "Seller":
            # Check if seller received any bids
            if self.bids_received:
                self.find_highest_bidder()

                # Start negotiation between seller and highest bidder
                self.negotiation(self.bids_received, self.highest_bid)

            else:
                self.n_tr_nosuccess += 1
               
    def stage4(self):
        
        if self.market_status == "Buyer" and self.property is None:
            self.n_tr_nosuccess += 1
           
        """Fourth stage of household step:
            1) If unsuccessful search > time limit, leave area (buyers)
            2) If unsuccessful sales > time limit, give up (sellers)
        """
        buyer_limit = self.model.buyer_timelimit * self.model.kY
        seller_limit = self.model.seller_timelimit * self.model.kY

        # Buyers leave market after predefined timelimit
        if self.market_status == "Buyer" and self.n_tr_nosuccess >= buyer_limit:
            self.model.remove_household(self)

        # Sellers give up on selling after predefined timelimit
        elif (self.market_status == "Seller" and
              self.n_tr_nosuccess >= seller_limit):
            self.market_status = "Inactive"
            self.n_tr_nosuccess = 0
            self.property.ask_price = None
            self.moving_wait_time = self.model.not_moving_steps
        elif self.market_status == "Inactive":
            self.property.ask_price = None

def log_household_parameters():
        """Logs household model parameters once at the beginning of the simulation."""

        logging.info("=" * 40)
        logging.info("HOUSEHOLD PARAMETERS")
        logging.info("=" * 40)

        for var_name, var_value in globals().items():
            if var_name.isupper():  # Only log constants (uppercase variables)
                logging.info(f"{var_name}: {var_value}")

        logging.info("=" * 40)

