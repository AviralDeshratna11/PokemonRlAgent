# Pokémon RL World Model - VS Code Implementation

A complete implementation of a Hierarchical Model-Based Reinforcement Learning (HMBRL) agent for playing Pokémon games, based on the comprehensive technical guide.

## 🎮 Project Overview

This project implements a sophisticated RL agent that learns to play Pokémon using:
- **Hierarchical RL (HRL)**: Decomposes the 25-hour game into manageable sub-tasks
- **World Models**: Learns environment dynamics to train efficiently in "imagination"
- **RAM-based observations**: Direct memory reading for perfect game state information

## 🚀 Quick Start in VS Code

### 1. Clone/Setup Project in VS Code

```bash
# Open VS Code
code pokemon_rl_project

# Or clone if using git
git clone <your-repo>
cd pokemon_rl_project
code .
```

### 2. Install VS Code Extensions

Install these recommended extensions for the best development experience:
- **Python** (ms-python.python)
- **Pylance** (ms-python.vscode-pylance)
- **Jupyter** (ms-toolsai.jupyter)
- **GitLens** (eamodio.gitlens)

### 3. Setup Python Environment

Open the integrated terminal in VS Code (`Ctrl+`` ` or `Cmd+`` `) and run:

```bash
# Make setup script executable
chmod +x setup.sh

# Run setup (installs mGBA and dependencies)
./setup.sh

# Or manually:
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Configure VS Code for the Project

Create `.vscode/settings.json`:

```json
{
    "python.defaultInterpreterPath": "${workspaceFolder}/venv/bin/python",
    "python.linting.enabled": true,
    "python.linting.pylintEnabled": true,
    "python.formatting.provider": "black",
    "python.terminal.activateEnvironment": true,
    "files.exclude": {
        "**/__pycache__": true,
        "**/*.pyc": true
    }
}
```

### 5. Create Launch Configuration

Create `.vscode/launch.json` for debugging:

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Train Pokemon RL",
            "type": "python",
            "request": "launch",
            "program": "${workspaceFolder}/main.py",
            "args": [
                "--rom", "path/to/your/pokemon_firered.gba",
                "--config", "config.yaml"
            ],
            "console": "integratedTerminal",
            "justMyCode": false
        }
    ]
}
```

## 📁 Project Structure

```
pokemon_rl_project/
├── environment.py       # Pokemon environment wrapper (mGBA interface)
├── world_model.py       # Hierarchical World Model architecture
├── training.py          # Three-phase training loop
├── main.py             # Main training script
├── config.yaml         # Training configuration
├── requirements.txt    # Python dependencies
├── setup.sh           # Setup script for mGBA
└── README.md          # This file
```

## 🏗️ Architecture Components

### 1. **Environment Layer** (`environment.py`)
- Interfaces with mGBA emulator
- Reads game memory directly (RAM-based observations)
- Converts game state to 1D "Ground Truth" vector

### 2. **World Model** (`world_model.py`)
Three neural network components:
- **Encoder (V)**: Compresses observations to latent space
- **Dynamics (M)**: Learns game rules in latent space
- **Controller (C)**: Actor-Critic policy

### 3. **Training Loop** (`training.py`)
Three-phase cycle:
1. **Data Collection**: Interact with real game
2. **World Model Training**: Learn environment dynamics
3. **Policy Learning**: Train in imagination

## 🎯 Key Features

- **Hierarchical Architecture**: High-level (subgoals) + Low-level (actions)
- **Model-Based RL**: Learns from imagined trajectories
- **Efficient RAM Reading**: No computer vision needed
- **Checkpoint System**: Save/resume training

## 🔧 Training Your Agent

### Basic Training
```bash
python main.py --rom pokemon_firered.gba
```

### Resume from Checkpoint
```bash
python main.py --rom pokemon_firered.gba --checkpoint checkpoint_cycle_50.pt
```

### Custom Configuration
Edit `config.yaml` to adjust:
- Model architecture (latent dimensions, hidden sizes)
- Training hyperparameters (learning rates, batch size)
- Reward shaping values
- Training schedule

## 📊 Monitoring Training in VS Code

### Using the Debug Console
1. Set breakpoints in training loop
2. Press F5 to start debugging
3. Inspect variables in Variables panel

### TensorBoard Integration
```bash
# In terminal
tensorboard --logdir logs/

# View at http://localhost:6006
```

### Live Metrics
The training script prints:
- Episode rewards
- Loss values
- Training progress

## 🐛 Debugging Tips

### Common Issues and Solutions

1. **mGBA Import Error**
   ```python
   # Check if mGBA is properly installed
   import mgba.core  # Should work if setup correctly
   ```

2. **ROM Not Loading**
   - Ensure ROM path is correct
   - Use FireRed v1.0 for best compatibility

3. **Memory Errors**
   - Reduce batch_size in config.yaml
   - Check CUDA memory if using GPU

## 📈 Performance Optimization

### VS Code Performance Tips
- Use Python debugger sparingly during training (slows execution)
- Enable GPU if available: `--device cuda`
- Adjust `emulator_speed` in config for faster data collection

### Training Optimization
- Start with smaller `imagination_horizon` (5-10)
- Increase `buffer_size` for more diverse experience
- Tune learning rates based on loss curves

## 🔬 Experimentation in VS Code

### Jupyter Notebook Integration
Create notebooks for experimentation:
1. Create `experiments.ipynb`
2. VS Code will use integrated Jupyter
3. Test components interactively

### Quick Testing Script
```python
# test_components.py
from environment import PokemonEnvironment
from world_model import HierarchicalWorldModel

# Test environment
env = PokemonEnvironment("rom.gba")
obs = env.reset()
print(f"Observation shape: {obs.shape}")

# Test model
model = HierarchicalWorldModel(len(obs))
print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
```

## 🎓 Understanding the Implementation

### Key Concepts:
1. **Sparse Rewards**: Solved by hierarchical decomposition
2. **Credit Assignment**: Solved by world model imagination
3. **Long Horizons**: Managed by temporal abstraction

### Critical Implementation Details:
- RAM addresses are for FireRed v1.0
- Observation vector includes position, party, items, progress flags
- Two-level hierarchy: subgoals and primitive actions
- Imagination horizon of 15 steps for efficient credit assignment

## 📚 References

Based on the technical guide "Building a Pokémon RL World Model" and research on:
- Hierarchical Reinforcement Learning (HRL)
- World Models (Dreamer, PlaNet)
- Model-Based RL (MBRL)

## 🤝 Contributing

Feel free to extend this implementation with:
- Additional reward shaping
- Curiosity-driven exploration
- Multi-game support (Emerald, Ruby/Sapphire)
- Visualization tools

## ⚠️ Legal Note

This project requires a legally-owned Pokémon ROM file. The code is for educational purposes only.

---

**Happy Training! 🚀** Use VS Code's integrated terminal to monitor your agent's progress as it learns to become a Pokémon Master!
