from stable_baselines3 import PPO
import os

def train_agent(env, total_timesteps=100000):
    """
    Trains a PPO agent in the provided environment.
    """
    # 1. Ensure the models directory exists
    os.makedirs("models", exist_ok=True)

    # 2. Instantiate the PPO Agent
    # We use 'MlpPolicy' because our stock data is a 1D vector of numbers.
    # 'device="mps"' is CRITICAL for your M3's GPU acceleration.
    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        device="mps"  # Uses Apple Silicon Metal Performance Shaders
    )

    print(f"Starting training for {total_timesteps} steps on M3 GPU... 🚀")
    
    # 3. Start the learning process
    model.learn(total_timesteps=total_timesteps)

    # 4. Save the trained brain
    model_path = "models/nifty_ppo_agent"
    model.save(model_path)
    print(f"Model saved successfully at: {model_path}")
    
    return model