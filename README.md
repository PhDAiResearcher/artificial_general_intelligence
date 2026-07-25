ArcAGI Agent
A PyTorch implementation of a MuZero-style reinforcement learning agent for the ArcAGI (Arcade AGI) environment. This agent learns to play arcade games through self-play, using a learned world model to plan and make decisions.

🎯 Overview
This project implements a neural network-based agent that learns to play ArcAGI games using a combination of:

Representation Network: Converts raw visual input (64x64 frames) into a compressed latent state

World Model (Dynamics Network): Predicts next states and rewards given current state and action

Decision Network (Prediction Network): Outputs policy (action probabilities) and value (state evaluation)

The architecture follows the principles of the MuZero algorithm but is simplified and adapted for the ArcAGI environment.

🏗️ Architecture
text
          ┌──────────────────────────────────────────────────────────────┐
          │                    AI_AGENT (MuZero-Style)                  │
          └──────────────────────────────────────────────────────────────┘
                                    │
                    ┌───────────────┼───────────────┐
                    ▼               ▼               ▼
          ┌─────────────────┐ ┌──────────┐ ┌─────────────────────┐
          │  Representation │ │  World   │ │     Decision        │
          │    Network      │ │  Model   │ │     Network         │
          │   (CNN-based)   │ │  (MLP)   │ │     (MLP)           │
          └─────────────────┘ └──────────┘ └─────────────────────┘
                    │               │               │
                    ▼               ▼               ▼
              Visual Input   Dynamics Model    Policy + Value
              (64x64 frame)  (state + action)   (action prob + state value)
Network Components
1. Representation Network
Input: 64x64 grayscale game frame

Architecture: 3 convolutional layers with max pooling + fully connected layer

Output: 256-dimensional latent state vector

Purpose: Compress high-dimensional visual input into meaningful features

2. World Model (Dynamics Network)
Input: 256-dim latent state + one-hot encoded action (4 actions)

Architecture: 2-layer MLP (256+4 → 512 → 257)

Output: Next latent state + predicted reward

Purpose: Learn game dynamics without accessing the game engine

3. Decision Network (Prediction Network)
Input: 256-dim latent state

Architecture: Separate linear layers for policy and value

Output: Action probabilities (softmax) + State value (-1 to 1)

Purpose: Make decisions and evaluate states

🎮 Supported Actions
The agent supports 4 actions in the ArcAGI environment:

0: Up

1: Right

2: Down

3: Left

📊 Training Process
Experience Collection
Agent observes current frame (64x64)

Selects action using ε-greedy exploration

Executes action in environment

Receives reward and next state

Stores experience in replay buffer

Learning
Batch Size: 16 experiences

Optimizer: Adam (lr=0.001)

Loss Functions:

Value Loss: MSE between predicted and target values

Reward Loss: MSE between predicted and actual rewards

Policy Loss: Cross-entropy between predicted and target policies

Discount Factor: 0.97

Exploration Strategy
First 100 steps: Random/cyclic exploration

After 100 steps: Greedy action selection (argmax policy)

📁 Directory Structure & Output
The agent automatically creates a timestamped training directory:

text
training_records_YYYYMMDD_HHMMSS/
├── frames/          # Frame snapshots (PNG)
│   └── step_XXXXXX.png
├── models/          # Model checkpoints
│   └── model_step_XXXXXX.pth
├── memory/          # Experience buffers
│   └── memory_step_XXXXXX.pkl
└── training_log.txt # Training metrics log
Saved Frame Format
Dimensions: 64x64 pixels

Color Map: Viridis

Title: Step number, action taken, reward received

Saved Model Format
python
{
    'step': int,
    'model_state_dict': dict,  # All network parameters
    'optimizer_state_dict': dict,
    'action_size': int,
    'actions_list': list,
    'value_loss': float,
    'reward_loss': float,
    'policy_loss': float
}
🚀 Quick Start
Installation
bash
# Clone the repository
git clone https://github.com/yourusername/arcagi-muzero-agent
cd arcagi-muzero-agent

# Install dependencies
pip install torch numpy matplotlib arc_agi
Basic Usage
python
import arc_agi
from agent import AI_AGENT

# Initialize agent and environment
agent = AI_AGENT()
env = arc_agi.Arcade().make("ls20")

# Setup networks based on environment
agent.perceive(env)

# Train the agent
agent.play_and_learn(steps=100000, save_interval=5000)
Custom Training Parameters
python
# Train for more steps with frequent saves
agent.play_and_learn(steps=200000, save_interval=1000)

# Train for fewer steps with less frequent saves
agent.play_and_learn(steps=10000, save_interval=2000)
🔧 Configuration Parameters
Parameter	Default	Description
learning_rate	0.001	Adam optimizer learning rate
batch_size	16	Experience replay batch size
discount_factor	0.97	Future reward discount factor
memory_size	100,000	Maximum replay buffer size
exploration_steps	100	Number of initial random steps
hidden_dim	256	Latent state dimension
save_interval	5000	Steps between model saves
📈 Training Monitoring
The agent provides real-time training metrics:

text
Step   50 | V: 0.123 | R: 0.045 | P: 1.234 | Reward:  0.50
Step  100 | V: 0.098 | R: 0.032 | P: 1.102 | Reward:  0.75
V: Value loss (state value prediction error)

R: Reward loss (reward prediction error)

P: Policy loss (action selection error)

Reward: Immediate reward received

🧠 Architecture Details
Convolutional Layers (Representation Network)
Layer 1: Conv2d(1→32, 3x3) + MaxPool(2x2)

Layer 2: Conv2d(32→64, 3x3) + MaxPool(2x2)

Layer 3: Conv2d(64→128, 3x3) + MaxPool(2x2)

Output: 8192 → 256 (Fully Connected)

MLP Layers (World Model)
Layer 1: Linear(260→512) + ReLU

Layer 2: Linear(512→257)

Output split: 256 (next state) + 1 (reward)

MLP Layers (Decision Network)
Policy: Linear(256→4)

Value: Linear(256→1)

💡 Tips for Training
Start with simple games: Begin with easier ArcAGI games like "ls20" before progressing to more complex ones

Monitor loss values:

Value loss < 0.1: Good state value prediction

Reward loss < 0.1: Good reward prediction

Policy loss: Decreasing means improving action selection

Adjust exploration: Increase exploration_steps for more exploration in complex environments

Save frequency: More frequent saves = more snapshots but more disk space usage

Memory size: Larger buffer = more experience diversity but more memory usage

🔄 Loading Saved Models
python
# Load a saved model
checkpoint = torch.load('models/model_step_005000.pth')
agent.load_state_dict(checkpoint['model_state_dict'])
agent.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
🛠️ Troubleshooting
Common Issues
"Frame dimension mismatch"

Ensure frames are correctly preprocessed (channels × height × width)

The agent expects (1, 64, 64) for grayscale frames

"CUDA out of memory"

Reduce batch size

Train on CPU by setting torch.device('cpu')

"Slow training"

Reduce save_interval (less frequent I/O)

Reduce memory size

Use smaller network architecture

📝 License
This project is open-source and available under the MIT License.

🤝 Contributing
Contributions are welcome! Please feel free to submit a Pull Request.

📚 References
MuZero: Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model

ArcAGI Environment

📧 Contact
For questions or feedback, please open an issue on GitHub.
