from src.data_utils import get_ai_ready_data
from src.environment import EquityTradingEnv
from src.agent import train_agent

def main():
    # STEP 1: Fetch and Preprocess Data
    print("--- Phase 1: Data Preparation ---")
    features_df, price_df, scaler = get_ai_ready_data(symbol="^NSEI", period="5y")
    print(f"Data Loaded: {len(features_df)} trading days processed.\n")

    # STEP 2: Initialize the World (Environment)
    print("--- Phase 2: Environment Setup ---")
    env = EquityTradingEnv(
        features_df=features_df, 
        price_df=price_df, 
        initial_balance=100000, 
        target_profit=20000
    )

    # STEP 3: Train the Brain (Agent)
    print("--- Phase 3: AI Training ---")
    model = train_agent(env, total_timesteps=50000)

    print("\n--- ALL PHASES COMPLETE ---")
    print("Your AI is trained. You can now use model.predict(obs) to trade!")

    # STEP 4: Test the Trained Model
    print("\n--- Phase 4: Model Testing ---")
    obs = env.reset()  # Reset the environment to the initial state
    done = False
    total_rewards = 0
    total_trades = 0  # Counter for total trades

    while not done:
        # Use the trained model to predict the action
        action, _states = model.predict(obs)
        obs, reward, done, info = env.step(action)
        total_rewards += reward

        # Count trades (Buy or Sell actions)
        if action in [1, 2]:  # 1 = Buy, 2 = Sell
            total_trades += 1

        # Optional: Print the current state
        print(f"Step: {env.current_step}, Action: {action}, Reward: {reward:.2f}, Total Value: {info['total_val']:.2f}")

    print(f"\nTesting Complete! Total Rewards: {total_rewards:.2f}")
    print(f"Total Trades Executed: {total_trades}")

if __name__ == "__main__":
    main()