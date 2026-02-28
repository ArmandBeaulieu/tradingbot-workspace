"""
Reinforcement Learning Trading Agent
Deep RL agent using PPO/A2C for automated trading decisions
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
import gym
from gym import spaces
from loguru import logger
import os

from stable_baselines3 import PPO, A2C, DDPG
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold, BaseCallback

from config import Config, ModelPaths


class CryptoTradingEnv(gym.Env):
    """Custom trading environment for RL agent"""
    
    def __init__(
        self,
        df: pd.DataFrame,
        initial_balance: float = 10000,
        transaction_fee: float = 0.006,
        lookback_window: int = 60
    ):
        """
        Initialize trading environment
        
        Args:
            df: DataFrame with OHLCV and features
            initial_balance: Starting capital
            transaction_fee: Trading fee percentage
            lookback_window: Number of past candles to observe
        """
        super(CryptoTradingEnv, self).__init__()
        
        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.transaction_fee = transaction_fee
        self.lookback_window = lookback_window
        
        # State: price data + features + account info
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(lookback_window, df.shape[1] + 3),  # +3 for balance, position, price
            dtype=np.float32
        )
        
        # Action: single signed continuous action in [-1, 1]
        # negative -> sell fraction of current position
        # positive -> buy fraction of available balance
        # magnitude is fraction (0..1)
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            shape=(1,),
            dtype=np.float32
        )
        
        self.reset()
        logger.info("CryptoTradingEnv initialized")
    
    def reset(self):
        """Reset environment to initial state"""
        self.current_step = self.lookback_window
        self.balance = self.initial_balance
        self.position = 0  # Number of coins held
        self.total_profit = 0
        self.trades = []
        self.prev_portfolio_value = self.initial_balance
        
        return self._get_observation()
    
    def _get_observation(self):
        """Get current state observation"""
        # Get historical window
        window_data = self.df.iloc[
            self.current_step - self.lookback_window:self.current_step
        ].values
        
        # Add account state to each timestep
        current_price = self.df.iloc[self.current_step]['Close']
        account_state = np.array([
            self.balance / self.initial_balance,
            self.position * current_price / self.initial_balance,
            current_price
        ])
        
        # Broadcast account state across window
        account_states = np.tile(account_state, (self.lookback_window, 1))
        
        # Combine
        observation = np.concatenate([window_data, account_states], axis=1)
        
        return observation.astype(np.float32)
    
    def step(self, action):
        """Execute one trading step"""
        current_price = self.df.iloc[self.current_step]['Close']
        
        # Normalize action to scalar
        if hasattr(action, '__len__'):
            a = float(action[0])
        else:
            a = float(action)

        # Clip to [-1,1]
        a = max(-1.0, min(1.0, a))

        reward = 0.0

        if a > 0:
            # Buy: fraction `a` of max affordable
            max_buyable = self.balance / (current_price * (1 + self.transaction_fee))
            buy_amount = max_buyable * float(a)
            if buy_amount > 0:
                cost = buy_amount * current_price * (1 + self.transaction_fee)
                if cost <= self.balance and cost > 0:
                    self.balance -= cost
                    self.position += buy_amount
                    self.trades.append({
                        'step': self.current_step,
                        'type': 'buy',
                        'price': current_price,
                        'amount': buy_amount,
                        'cost': cost
                    })
        elif a < 0:
            # Sell: fraction `-a` of current position
            sell_amount = self.position * float(-a)
            if sell_amount > 0:
                revenue = sell_amount * current_price * (1 - self.transaction_fee)
                self.balance += revenue
                self.position -= sell_amount
                self.trades.append({
                    'step': self.current_step,
                    'type': 'sell',
                    'price': current_price,
                    'amount': sell_amount,
                    'revenue': revenue
                })
        
        # Calculate reward as incremental portfolio change (not cumulative)
        portfolio_value = self.balance + self.position * current_price
        reward = portfolio_value - getattr(self, 'prev_portfolio_value', self.initial_balance)

        # Small penalty for trading costs to discourage excessive churning
        if len(self.trades) > 0 and self.trades[-1]['step'] == self.current_step:
            reward -= 0.0001

        # update prev portfolio for next step
        self.prev_portfolio_value = portfolio_value
        
        # Move to next step
        self.current_step += 1
        
        # Check if done
        done = self.current_step >= len(self.df) - 1
        
        if done:
            self.total_profit = portfolio_value - self.initial_balance
        
        observation = self._get_observation() if not done else np.zeros(self.observation_space.shape)
        
        return observation, reward, done, {
            'portfolio_value': portfolio_value,
            'total_profit': self.total_profit,
            'num_trades': len(self.trades)
        }
    
    def render(self, mode='human'):
        """Render environment state"""
        current_price = self.df.iloc[self.current_step]['Close']
        portfolio_value = self.balance + self.position * current_price
        
        print(f"Step: {self.current_step}")
        print(f"Price: ${current_price:.2f}")
        print(f"Balance: ${self.balance:.2f}")
        print(f"Position: {self.position:.4f}")
        print(f"Portfolio Value: ${portfolio_value:.2f}")
        print(f"Total Trades: {len(self.trades)}")
        print("-" * 50)


class RLTradingAgent:
    """Reinforcement Learning trading agent"""
    
    def __init__(self, algorithm: str = None):
        """
        Initialize RL agent
        
        Args:
            algorithm: 'PPO', 'A2C', or 'DDPG'
        """
        self.algorithm = algorithm or Config.RL_ALGORITHM
        self.model = None
        self.env = None
        
        logger.info(f"RLTradingAgent initialized with {self.algorithm}")
    
    def create_environment(
        self,
        df: pd.DataFrame,
        initial_balance: float = None
    ) -> CryptoTradingEnv:
        """Create trading environment"""
        balance = initial_balance or Config.INITIAL_CAPITAL
        # If a trained model is already loaded, ensure the dataframe feature
        # width matches what the model expects (pad or truncate as needed).
        if self.model is not None:
            try:
                obs_shape = None
                # Try to read expected observation shape from the model's policy
                if hasattr(self.model, 'policy') and hasattr(self.model.policy, 'observation_space'):
                    obs_space = self.model.policy.observation_space
                    obs_shape = getattr(obs_space, 'shape', None)

                if obs_shape is not None and len(obs_shape) == 2:
                    # obs_shape == (lookback_window, feature_count_with_account)
                    expected_feature_with_account = obs_shape[1]
                    # subtract 3 account columns to get expected df feature count
                    expected_df_cols = expected_feature_with_account - 3

                    current_cols = df.shape[1]
                    if current_cols < expected_df_cols:
                        # Pad missing columns with zeros
                        num_pad = expected_df_cols - current_cols
                        for i in range(num_pad):
                            df[f'PAD_{i}'] = 0.0
                        logger.warning(f"Padded dataframe with {num_pad} zero columns to match model feature size")
                    elif current_cols > expected_df_cols:
                        # Truncate extra columns
                        df = df.iloc[:, :expected_df_cols]
                        logger.warning(f"Truncated dataframe from {current_cols} to {expected_df_cols} columns to match model feature size")
            except Exception as e:
                logger.warning(f"Could not adjust dataframe to model observation shape: {e}")

        env = CryptoTradingEnv(df=df, initial_balance=balance)
        return env
    
    def train(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame = None,
        total_timesteps: int = None,
        ent_coef: float = None,
        eval_freq: int = 5000
    ):
        """
        Train the RL agent
        
        Args:
            train_df: Training data
            val_df: Validation data
            total_timesteps: Total training steps
        """
        logger.info(f"Starting RL agent training with {self.algorithm}...")
        
        timesteps = total_timesteps or Config.RL_TRAINING_TIMESTEPS
        ent = ent_coef if ent_coef is not None else 0.0005
        
        # Create training environment
        self.env = self.create_environment(train_df)
        vec_env = DummyVecEnv([lambda: self.env])
        
        # Create model (with reduced entropy coefficient)
        if self.algorithm == 'PPO':
            self.model = PPO(
                'MlpPolicy',
                vec_env,
                learning_rate=Config.RL_LEARNING_RATE,
                gamma=Config.RL_GAMMA,
                verbose=1,
                tensorboard_log="./logs/tensorboard/",
                ent_coef=ent
            )
        elif self.algorithm == 'A2C':
            self.model = A2C(
                'MlpPolicy',
                vec_env,
                learning_rate=Config.RL_LEARNING_RATE,
                gamma=Config.RL_GAMMA,
                verbose=1
            )
        elif self.algorithm == 'DDPG':
            self.model = DDPG(
                'MlpPolicy',
                vec_env,
                learning_rate=Config.RL_LEARNING_RATE,
                gamma=Config.RL_GAMMA,
                verbose=1
            )
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")
        
        # Setup callbacks
        callbacks = []
        
        if val_df is not None:
            # Create evaluation environment and attach EvalCallback
            eval_env = DummyVecEnv([lambda: self.create_environment(val_df)])
            eval_callback = EvalCallback(
                eval_env,
                best_model_save_path='./logs/best_model/',
                log_path='./logs/eval/',
                eval_freq=eval_freq,
                deterministic=False,
                render=False
            )
            callbacks.append(eval_callback)

            # Action logging callback (runs periodic stochastic rollouts and logs mean/std of actions)
            class ActionLoggingCallback(BaseCallback):
                def __init__(self, eval_env, eval_freq=eval_freq, n_eval_episodes=3, verbose=0):
                    super().__init__(verbose)
                    self.eval_env = eval_env
                    self.eval_freq = eval_freq
                    self.n_eval_episodes = n_eval_episodes
                    # local import to avoid closure issues
                    import os as _os
                    _os.makedirs('logs', exist_ok=True)
                    self.out_path = _os.path.join('logs', 'rl_action_stats.csv')
                    # write header
                    if not _os.path.exists(self.out_path):
                        with open(self.out_path, 'w') as f:
                            f.write('timesteps,mean,std,n_actions\n')

                def _on_step(self) -> bool:
                    try:
                        if self.num_timesteps % self.eval_freq == 0:
                            actions = []
                            for ep in range(self.n_eval_episodes):
                                obs = self.eval_env.reset()
                                done = False
                                while not done:
                                    action, _ = self.model.predict(obs, deterministic=False)
                                    a = float(action[0]) if hasattr(action, '__len__') else float(action)
                                    actions.append(a)
                                    obs, _, done, _ = self.eval_env.step(action)
                            import numpy as _np
                            mean = float(_np.mean(actions)) if len(actions) > 0 else 0.0
                            std = float(_np.std(actions)) if len(actions) > 0 else 0.0
                            with open(self.out_path, 'a') as f:
                                f.write(f"{self.num_timesteps},{mean},{std},{len(actions)}\n")
                    except Exception:
                        pass
                    return True

            callbacks.append(ActionLoggingCallback(self.create_environment(val_df)))
        
        # Train
        self.model.learn(
            total_timesteps=timesteps,
            callback=callbacks
        )
        
        logger.success(f"RL agent training complete!")
        
        # Save model
        self.save()
        
        # Post-training: if validation data provided, run a stochastic rollout
        # to collect action distribution and rewards for analysis.
        if val_df is not None:
            try:
                logger.info("Running post-training stochastic rollout on validation data...")
                val_env = self.create_environment(val_df, initial_balance=Config.INITIAL_CAPITAL)
                obs = val_env.reset()
                done = False
                actions = []
                rewards = []
                steps = 0
                while not done and steps < len(val_df):
                    action, _ = self.predict_action(obs, deterministic=False)
                    # normalize action value
                    a = float(action[0]) if hasattr(action, '__len__') else float(action)
                    actions.append(a)
                    obs, reward, done, info = val_env.step(action)
                    rewards.append(float(reward))
                    steps += 1

                # Save actions and rewards
                import os, csv
                os.makedirs('logs', exist_ok=True)
                act_out = 'logs/rl_validation_actions.csv'
                with open(act_out, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['step', 'action', 'reward'])
                    for i, (aa, rr) in enumerate(zip(actions, rewards)):
                        writer.writerow([i, aa, rr])

                logger.success(f"Saved validation actions to {act_out}")
            except Exception as e:
                logger.warning(f"Post-training validation rollout failed: {e}")
    
    def predict_action(
        self,
        observation: np.ndarray,
        deterministic: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict action for given observation
        
        Args:
            observation: Current state
            deterministic: Use deterministic policy
        
        Returns:
            Action and state
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        action, state = self.model.predict(observation, deterministic=deterministic)
        return action, state
    
    def backtest(
        self,
        test_df: pd.DataFrame,
        initial_balance: float = None,
        deterministic: bool = False
    ) -> Dict:
        """
        Backtest the agent
        
        Args:
            test_df: Test data
            initial_balance: Starting capital
        
        Returns:
            Backtest results
        """
        logger.info("Starting backtest...")
        
        env = self.create_environment(test_df, initial_balance)
        obs = env.reset()
        
        done = False
        total_reward = 0
        
        while not done:
            action, _ = self.predict_action(obs, deterministic=deterministic)
            obs, reward, done, info = env.step(action)
            total_reward += reward
        
        results = {
            'total_profit': env.total_profit,
            'total_return': (env.total_profit / env.initial_balance) * 100,
            'num_trades': len(env.trades),
            'final_balance': env.balance,
            'final_position': env.position,
            'trades': env.trades
        }
        
        logger.success(f"Backtest complete!")
        logger.info(f"Total Return: {results['total_return']:.2f}%")
        logger.info(f"Total Trades: {results['num_trades']}")
        
        return results
    
    def save(self, path: str = None):
        """Save model"""
        path = path or ModelPaths.RL_MODEL
        if self.model:
            self.model.save(path)
            logger.success(f"RL model saved to {path}")
    
    def load(self, path: str = None):
        """Load model"""
        path = path or ModelPaths.RL_MODEL
        
        try:
            if self.algorithm == 'PPO':
                self.model = PPO.load(path)
            elif self.algorithm == 'A2C':
                self.model = A2C.load(path)
            elif self.algorithm == 'DDPG':
                self.model = DDPG.load(path)
            
            logger.success(f"RL model loaded from {path}")
        except Exception as e:
            logger.error(f"Error loading RL model: {e}")
            raise


if __name__ == "__main__":
    # Test RL agent
    from data_fetcher import CoinbaseDataFetcher
    from feature_engineering import FeatureEngineer
    from datetime import datetime, timedelta
    
    ModelPaths.ensure_directories()
    
    # Fetch data
    fetcher = CoinbaseDataFetcher()
    end = datetime.utcnow()
    start = end - timedelta(days=180)
    df = fetcher.get_historical_candles('BTC-USD', start, end, '3600')
    
    # Engineer features
    engineer = FeatureEngineer()
    df_features = engineer.engineer_all_features(df, include_labels=False)
    
    # Split data
    split_idx = int(len(df_features) * 0.8)
    train_df = df_features.iloc[:split_idx]
    test_df = df_features.iloc[split_idx:]
    
    # Train RL agent
    agent = RLTradingAgent(algorithm='PPO')
    agent.train(train_df, val_df=test_df, total_timesteps=50000)
    
    # Backtest
    results = agent.backtest(test_df)
    print(f"Backtest Results: {results}")
