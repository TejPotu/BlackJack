# Easy21 - Reinforcement Learning Project

This project implements various reinforcement learning algorithms on a simplified blackjack game called Easy21. The project demonstrates the progression from tabular methods to function approximation techniques.

## Table of Contents

- [Overview](#overview)
- [Game Rules](#game-rules)
- [Project Structure](#project-structure)
- [Algorithms Implemented](#algorithms-implemented)
- [Requirements](#requirements)
- [Usage](#usage)
- [Results](#results)

## Overview

Easy21 is a variant of blackjack with simplified rules. This project explores different reinforcement learning approaches to learn an optimal policy for playing the game:

1. **Monte-Carlo Control** - Learning from complete episodes
2. **Temporal Difference (TD) Learning** - Learning with eligibility traces
3. **Linear Function Approximation** - Scaling TD learning to continuous state spaces

## Game Rules

### Easy21 Rules:
- **Deck**: Cards valued 1-10
- **Card Colors**: 
  - Red cards (1/3 probability): Negative value
  - Black cards (2/3 probability): Positive value
- **Game Flow**:
  - Dealer and player each start with one black card (value 1-10)
  - Player acts first, can "hit" (draw card) or "stick" (stop)
  - After player sticks, dealer draws cards until reaching 17 or higher
  - Dealer stops at 17 or busts (>21 or <0)
- **Rewards**:
  - Player wins (+1): Dealer busts or dealer value < player value
  - Player loses (-1): Player busts or dealer value > player value
  - Draw (0): Dealer value = player value
- **Valid States**: Player value [1-21], Dealer value [1-10]

## Project Structure

```
easy21.ipynb
├── 1. Implementation of Easy21
│   └── Easy21 class with draw(), initialize(), and step() methods
├── 2. Monte-Carlo Control
│   └── MC-based policy learning with epsilon-greedy exploration
├── 3. TD Learning
│   └── TD(λ) algorithm with eligibility traces for different lambda values
└── 4. Linear Function Approximation
    └── Linear TD(λ) with feature vectors for state representation
```

## Algorithms Implemented

### 1. Monte-Carlo Control
- Learns from complete episodes
- Updates Q-values based on the return (cumulative reward)
- Uses epsilon-greedy exploration
- **Key Formula**: `Q(s,a) ← Q(s,a) + α(G - Q(s,a))`

### 2. Temporal Difference (TD) Learning
- Bootstraps from subsequent state estimates
- Implements TD(λ) with eligibility traces
- Tests multiple lambda values (0.0 to 1.0)
- **Key Formula**: `Q(s,a) ← Q(s,a) + α·δ·E(s,a)`
  - δ: TD error
  - E(s,a): Eligibility trace

### 3. Linear Function Approximation
- Replaces tabular Q-values with linear approximation: `Q(s,a) = w^T·f(s,a)`
- Uses overlapping tile coding features:
  - **Dealer states**: 3 overlapping intervals [1-4], [4-7], [7-10]
  - **Player states**: 6 overlapping intervals [1-6], [4-9], [7-12], [10-15], [13-18], [16-21]
  - **Actions**: 2 (hit, stick)
  - **Total features**: 3 × 6 × 2 = 36 features
- Scalable to continuous state spaces

## Requirements

```
numpy
matplotlib
pandas
seaborn
dill (for pickling Q-values)
```

Install dependencies:
```bash
pip install numpy matplotlib pandas seaborn dill
```

## Usage

1. **Run the notebook**:
   ```bash
   jupyter notebook easy21.ipynb
   ```

2. **Execute cells in order**:
   - Cell 1: Load Easy21 environment and install dependencies
   - Cell 2: Run Monte-Carlo Control (generates Q.dill file)
   - Cell 3: Run TD Learning with various lambda values
   - Cell 4: Run Linear Function Approximation

3. **Expected outputs**:
   - 3D surface plots of learned value functions
   - MSE curves comparing different lambda values
   - Training progress with win rates

## Results

The project compares algorithm performance using:

- **Mean Squared Error (MSE)**: Measures difference between learned and true Q-values
- **Win Rate**: Percentage of episodes where player wins
- **Convergence Speed**: How quickly each algorithm learns

### Key Findings:

- **MC Control**: Accurate but slower convergence
- **TD Learning**: Faster convergence than MC, performance improves with optimal lambda
- **Linear Function Approximation**: Scales better to larger state spaces with minimal performance loss

## Output Files

- `Q.dill`: Saved Q-values from Monte-Carlo Control (used as ground truth)
- Plots displayed in notebook showing:
  - Optimal value functions (3D surface plots)
  - MSE per episode for different lambda values
  - Final MSE comparison across lambda values

## Key Functions

### Easy21 Class
- `draw()`: Samples a card (red with 1/3 probability, black with 2/3)
- `initialize()`: Starts new game with initial dealer and player cards
- `step(dealerValue, playerValue, action)`: Takes action, returns (next_dealer, next_player, reward, terminated)

### Learning Functions
- `policy(p, d)`: Epsilon-greedy policy selection
- `feature_vector(p, d, a)`: Creates binary feature representation
- `Q(p, d, a)`: Computes action-value using linear approximation

## Notes

- The project uses both tabular and function approximation approaches
- Eligibility traces enable credit assignment across multiple steps
- Feature vectors use overlapping tile coding for better generalization
- All algorithms use epsilon-greedy exploration with decaying exploration rate

## Course

This project is an assignment for **Reinforcement Learning** course by **David Silver**.

The assignment explores practical implementations of RL algorithms on a simplified game environment, bridging the gap between theoretical concepts and hands-on coding.

## Author

Developed as a reinforcement learning course project exploring tabular and linear approximation methods.
