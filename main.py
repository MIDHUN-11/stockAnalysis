from src.data_utils import get_ai_ready_data
from src.environment import EquityTradingEnv
from src.agent import train_agent

def main():
    # STEP 1: Fetch and Preprocess Data
    print("--- Phase 1: Data Preparation ---")
    # Pulling 5 years of Nifty 50 data
    features_df, price_df, scaler = get_ai_ready_data(symbol="^NSEI", period="5y")
    print(f"Data Loaded: {len(features_df)} trading days processed.\n")

    # STEP 2: Initialize the World (Environment)
    print("--- Phase 2: Environment Setup ---")
    # Setting initial balance to 1 Lakh and target profit to 20k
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

if __name__ == "__main__":
    main()