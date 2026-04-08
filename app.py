import gradio as gr
from stable_baselines3 import PPO
from src.environment import EquityTradingEnv
from src.data_utils import get_ai_ready_data
import pandas as pd

# Load the trained model
model = PPO.load("trained_model.zip")

# Define the environment setup
def create_env():
    # Fetch and preprocess data dynamically
    features_df, price_df, _ = get_ai_ready_data(symbol="^NSEI", period="1y")
    return EquityTradingEnv(features_df, price_df, initial_balance=100000, target_profit=20000)

env = create_env()

# Define the prediction function
def predict_action(observation):
    action, _ = model.predict(observation)
    return action

# Define the Gradio interface
def trade_step(obs):
    obs = list(map(float, obs.split(",")))  # Convert input to list of floats
    action = predict_action(obs)
    return f"Predicted Action: {action}"

# Create Gradio interface
interface = gr.Interface(
    fn=trade_step,
    inputs=gr.Textbox(label="Observation (comma-separated values)"),
    outputs="text",
    title="Equity Trading AI",
    description="Input the current observation to get the predicted action (Buy, Sell, Hold)."
)

if __name__ == "__main__":
    interface.launch()