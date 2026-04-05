import numpy as np
import pandas as pd
import gym
from gym import spaces

class EquityTradingEnv(gym.Env):  # Inherit from gym.Env
    def __init__(self, features_df, price_df, initial_balance=100000, target_profit=20000):
        super(EquityTradingEnv, self).__init__()
        self.features_df = features_df
        self.price_df = price_df
        self.initial_balance = initial_balance
        self.target_profit = target_profit

        # Define action space: 0 = Hold, 1 = Buy, 2 = Sell
        self.action_space = spaces.Discrete(3)

        # Define observation space
        # Observation includes normalized features and internal state (balance, shares held)
        num_features = features_df.shape[1]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(num_features + 2,), dtype=np.float32
        )

        self.reset()

    def reset(self):
        """Resets the environment for a new training episode."""
        self.balance = self.initial_balance
        self.shares_held = 0
        self.current_step = 0
        self.returns_history = []
        self.done = False
        return self._get_observation()

    def _get_observation(self):
        """The 'state()' function: returns what the AI sees right now."""
        # Get the normalized features from data_utils
        obs = self.features_df.iloc[self.current_step].values

        # Add internal state: [Normalized Balance, Normalized Shares]
        internal_state = np.array([
            self.balance / self.initial_balance,
            self.shares_held * self.price_df.iloc[self.current_step] / self.initial_balance
        ])

        return np.concatenate([obs, internal_state]).astype(np.float32)

    def step(self, action):
        """Executes one day of trading and calculates the Hybrid Reward."""
        current_price = self.price_df.iloc[self.current_step]
        prev_total_value = self.balance + (self.shares_held * current_price)

        # 1. Execute the Action
        if action == 1:  # BUY
            if self.balance > current_price:
                num_to_buy = self.balance // current_price
                self.balance -= num_to_buy * current_price
                self.shares_held += num_to_buy

        elif action == 2:  # SELL
            if self.shares_held > 0:
                self.balance += self.shares_held * current_price
                self.shares_held = 0

        # 2. Advance time
        self.current_step += 1

        # 3. Calculate New Value & Reward
        new_price = self.price_df.iloc[self.current_step]
        new_total_value = self.balance + (self.shares_held * new_price)

        # The 'Hunger' (Absolute Return)
        step_return = (new_total_value - prev_total_value) / (prev_total_value + 1e-6)
        self.returns_history.append(step_return)

        # The 'Sureness' (Volatility-adjusted)
        # We look at the last 10 days of returns to see if it was 'smooth'
        window = self.returns_history[-10:]
        volatility = np.std(window) if len(window) > 1 else 0.01

        sharpe_component = step_return / (volatility + 1e-6)

        # OUR HYBRID REWARD
        reward = (0.7 * sharpe_component) + (0.3 * step_return)

        # 4. Check if we are finished
        # Finish if: Out of data OR Target Profit reached
        profit = new_total_value - self.initial_balance
        if profit >= self.target_profit:
            reward += 10  # Bonus for hitting the goal!
            self.done = True

        if self.current_step >= len(self.price_df) - 1:
            self.done = True

        return self._get_observation(), reward, self.done, {"total_val": new_total_value}

    def render(self, mode="human"):
        """Optional: Render the environment (e.g., print current state)."""
        print(f"Step: {self.current_step}, Balance: {self.balance}, Shares Held: {self.shares_held}")