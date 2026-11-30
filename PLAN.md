# Project Idea: 3D Dynamic Obstacle-Avoiding Autonomous Delivery Robot

A simple 3D agent, shaped like a cube or capsule, navigates an enclosed arena while avoiding static and moving obstacles to reach a randomly positioned target (delivery zone). Since the project does not require vehicle physics (`WheelCollider`) or complex animations, it can be implemented relatively quickly using Unity ML-Agents. However, the inclusion of moving obstacles and randomized target positions ensures that the project meets the **moderate complexity** requirement.

## 1. Environment and Obstacles (3D & Moderate Obstacles)

- **Ground and Walls:** A square arena enclosed by walls, constructed using standard Unity primitives (`Plane` and `Cube`).
- **Static Obstacles:** 2–3 blocks positioned around the center of the arena, partially obstructing the agent's vision and movement paths (Tag: `Obstacle`).
- **Moving Obstacles:** 1–2 blocks moving back and forth between two predefined points at a constant speed using `Mathf.PingPong` (Tag: `MovingObstacle`).
- **Target:** A sphere or ground marker that spawns at a random valid position at the beginning of each episode, avoiding obstacle collisions (Tag: `Goal`).

## 2. Agent, Actions, and Sensors (RayPerceptionSensor3D)

- **Action Space (Discrete or Continuous):** Forward/backward movement and left/right rotation around the agent's vertical axis.
- **RayPerceptionSensor3D:** A `RayPerceptionSensor3D` component is attached to the front of the agent, with rays covering its front and sides (e.g., 7–9 rays across a 120°–180° field of view).
- **Detectable Tags:** `Wall`, `Obstacle`, `MovingObstacle`, and `Goal`.
- **Additional Observations:** Agent velocity can optionally be included as a vector observation. However, `RayPerceptionSensor3D` alone may provide sufficient environmental information for learning this task.

## 3. Reward Function (Reward Shaping)

- **Reaching the Goal:** `+1.0` reward. The episode terminates.
- **Collision with a Wall or Obstacle:** `-1.0` penalty. The episode terminates.
- **Step Penalty:** `-0.001` per step, encouraging the agent to avoid unnecessary movement and reach the target efficiently.

## 4. YAML Configuration, Hyperparameters, and TensorBoard

A `.yaml` configuration file will be created for training using the standard **Proximal Policy Optimization (PPO)** algorithm provided by Unity ML-Agents.

To evaluate the effects of different hyperparameters, at least 2–3 separate training runs will be conducted. Their results will be compared using TensorBoard metrics, including:

- Cumulative Reward
- Episode Length
- Policy Entropy

### Proposed Training Experiments

**Run 1 – Baseline**

Use standard PPO hyperparameters as the baseline:

- `learning_rate: 3.0e-4`
- `batch_size: 128`
- `gamma: 0.99`
- `beta: 5.0e-3`

**Run 2 – Exploration-Focused**

Increase the entropy coefficient (`beta`) to `1.0e-2` to encourage greater exploration. Observe whether this helps the agent discover alternative routes and navigate around moving obstacles more effectively.

**Run 3 – Learning Rate / Discount Factor Comparison**

Modify either the learning rate or the discount factor (`gamma`) to evaluate its impact on convergence and training performance.

For example, compare:

- `gamma: 0.95`
- `gamma: 0.99`

Analyze how the discount factor influences the agent's ability to balance immediate rewards against long-term rewards.

### Evaluation

Compare the three training runs using TensorBoard visualizations. Evaluate convergence speed, cumulative reward, episode length, and policy entropy to determine how different hyperparameter configurations affect the agent's learning efficiency and obstacle-avoidance performance.
