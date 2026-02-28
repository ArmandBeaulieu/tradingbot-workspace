"""
Quick Start Script
Easy setup and launch for the crypto trading bot
"""

import os
import sys
from pathlib import Path


def print_banner():
    """Print welcome banner"""
    print("\n" + "=" * 70)
    print("  ███████╗██╗     ██╗████████╗███████╗")
    print("  ██╔════╝██║     ██║╚══██╔══╝██╔════╝")
    print("  █████╗  ██║     ██║   ██║   █████╗  ")
    print("  ██╔══╝  ██║     ██║   ██║   ██╔══╝  ")
    print("  ███████╗███████╗██║   ██║   ███████╗")
    print("  ╚══════╝╚══════╝╚═╝   ╚═╝   ╚══════╝")
    print("\n  CRYPTO TRADING BOT")
    print("  ML-Powered Algorithmic Trading System")
    print("=" * 70 + "\n")


def check_environment():
    """Check if environment is set up"""
    print("Checking environment...")
    
    # Check if .env exists
    if not os.path.exists('.env'):
        print("❌ .env file not found")
        print("\nCreating .env from template...")
        
        if os.path.exists('.env.example'):
            with open('.env.example', 'r') as src, open('.env', 'w') as dst:
                dst.write(src.read())
            print("✅ Created .env file")
            print("\n⚠️  IMPORTANT: Edit .env and add your Coinbase API credentials!")
            print("   1. Open .env file")
            print("   2. Add COINBASE_API_KEY=your_key")
            print("   3. Add COINBASE_API_SECRET=your_secret")
            return False
        else:
            print("❌ .env.example not found")
            return False
    else:
        print("✅ .env file found")
    
    # Check if models directory exists
    if not os.path.exists('models'):
        print("⚠️  Models directory not found - will be created on first training")
        os.makedirs('models', exist_ok=True)
    else:
        print("✅ Models directory exists")
    
    # Check if logs directory exists
    if not os.path.exists('logs'):
        os.makedirs('logs', exist_ok=True)
        print("✅ Created logs directory")
    else:
        print("✅ Logs directory exists")
    
    return True


def show_menu():
    """Show main menu"""
    print("\nWhat would you like to do?")
    print("\n1. Train ML models (required before first use)")
    print("2. Run SPOT trading bot (paper trading)")
    print("3. Run FUTURES trading bot (paper trading)")
    print("4. Run backtest")
    print("5. Check system status")
    print("0. Exit")
    
    choice = input("\nEnter your choice (0-5): ").strip()
    return choice


def train_models():
    """Train models"""
    print("\n" + "=" * 70)
    print("TRAINING ML MODELS")
    print("=" * 70)
    print("\nThis will:")
    print("  • Download 1 year of BTC historical data")
    print("  • Engineer 50+ technical features")
    print("  • Train LSTM, CNN, and RL models")
    print("  • Save models to models/ directory")
    print("\n⏱️  Estimated time: 30-60 minutes on GPU, 2-3 hours on CPU")
    
    confirm = input("\nProceed with training? (y/n): ").strip().lower()
    
    if confirm == 'y':
        print("\nStarting training...")
        os.system(f"{sys.executable} train_models.py")
    else:
        print("Training cancelled")


def run_spot_bot():
    """Run spot trading bot"""
    print("\n" + "=" * 70)
    print("SPOT TRADING BOT")
    print("=" * 70)
    print("\nMode: Paper Trading (No real money)")
    print("Interval: 1 hour")
    
    confirm = input("\nStart bot? (y/n): ").strip().lower()
    
    if confirm == 'y':
        print("\nStarting SPOT bot...")
        print("Press Ctrl+C to stop\n")
        os.system(f"{sys.executable} main.py spot --mode paper --interval 1")
    else:
        print("Cancelled")


def run_futures_bot():
    """Run futures trading bot"""
    print("\n" + "=" * 70)
    print("FUTURES TRADING BOT")
    print("=" * 70)
    print("\nMode: Paper Trading (No real money)")
    print("Interval: 1 hour")
    print("Leverage: 2x")
    
    confirm = input("\nStart bot? (y/n): ").strip().lower()
    
    if confirm == 'y':
        print("\nStarting FUTURES bot...")
        print("Press Ctrl+C to stop\n")
        os.system(f"{sys.executable} main.py futures --mode paper --interval 1 --leverage 2")
    else:
        print("Cancelled")


def run_backtest():
    """Run backtest"""
    print("\n" + "=" * 70)
    print("BACKTESTING")
    print("=" * 70)
    print("\nTesting strategy on 6 months of historical data...")
    
    confirm = input("\nRun backtest? (y/n): ").strip().lower()
    
    if confirm == 'y':
        print("\nRunning backtest...")
        os.system(f"{sys.executable} backtest.py")
    else:
        print("Cancelled")


def check_status():
    """Check system status"""
    print("\n" + "=" * 70)
    print("SYSTEM STATUS")
    print("=" * 70)
    
    # Check models
    print("\n📊 ML Models:")
    models_dir = Path('models')
    if models_dir.exists():
        models = list(models_dir.glob('*.h5')) + list(models_dir.glob('*.zip'))
        if models:
            print(f"  ✅ {len(models)} model(s) found")
            for model in models:
                print(f"     • {model.name}")
        else:
            print("  ⚠️  No trained models found")
            print("     Run option 1 to train models")
    else:
        print("  ❌ Models directory not found")
    
    # Check logs
    print("\n📝 Logs:")
    logs_dir = Path('logs')
    if logs_dir.exists():
        logs = list(logs_dir.glob('*.log'))
        if logs:
            print(f"  ✅ {len(logs)} log file(s)")
        else:
            print("  ℹ️  No logs yet")
    else:
        print("  ⚠️  Logs directory not found")
    
    # Check config
    print("\n⚙️  Configuration:")
    if os.path.exists('.env'):
        print("  ✅ .env file configured")
        with open('.env', 'r') as f:
            content = f.read()
            if 'your_api_key_here' in content:
                print("  ⚠️  API credentials not set - using defaults")
            else:
                print("  ✅ API credentials configured")
    else:
        print("  ❌ .env file missing")


def main():
    """Main function"""
    print_banner()
    
    # Check environment
    if not check_environment():
        print("\n⚠️  Please configure your .env file before continuing")
        input("\nPress Enter to exit...")
        return
    
    while True:
        choice = show_menu()
        
        if choice == '0':
            print("\n👋 Goodbye!")
            break
        elif choice == '1':
            train_models()
        elif choice == '2':
            run_spot_bot()
        elif choice == '3':
            run_futures_bot()
        elif choice == '4':
            run_backtest()
        elif choice == '5':
            check_status()
        else:
            print("\n❌ Invalid choice. Please try again.")
        
        input("\nPress Enter to continue...")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
        sys.exit(0)
