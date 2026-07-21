#Implementação do código localmente

import os
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, Dense, Flatten
import matplotlib.pyplot as plt
import gymnasium as gym
import ale_py
import numpy as np
import cv2
from collections import deque
import random
from pathlib import Path

# Registra os jogos no Gym
gym.register_envs(ale_py)

print("TensorFlow:", tf.__version__)
print("Gymnasium:", gym.__version__)

gpus = tf.config.list_physical_devices("GPU")
if gpus:
    print(f"GPU encontrada: {gpus}")
else:
    print("Nenhuma GPU encontrada. O treinamento usará o processador (CPU).")

def preprocess(frame):
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    frame = cv2.resize(frame, (84, 84))
    frame = frame / 255.0
    return frame

class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)

def create_dqn(action_space):
    model = Sequential([
        Conv2D(32, 8, strides=4, activation="relu", input_shape=(84,84,1)),
        Conv2D(64, 4, strides=2, activation="relu"),
        Conv2D(64, 3, activation="relu"),
        Flatten(),
        Dense(512, activation="relu"),
        Dense(action_space, activation="linear")
    ])
    return model

# AMBIENTE DE TREINO (Sem render_mode para ser o mais rápido possível)
env = gym.make("ALE/MsPacman-v5")

model = create_dqn(int(env.action_space.n))
optimizer = tf.keras.optimizers.Adam(learning_rate=0.00025)
model.compile(loss="mse", optimizer=optimizer)

GAMMA = 0.99
EPSILON = 1.0
EPSILON_MIN = 0.1
EPSILON_DECAY = 0.995
BATCH_SIZE = 32
EPISODES = 2

replay_buffer = ReplayBuffer()
rewards_history = []

print("Iniciando o treinamento. Acompanhe os episódios pelo terminal...")

for episode in range(EPISODES):
    state_raw, info = env.reset()
    state = preprocess(state_raw)
    state = np.reshape(state, (1, 84, 84, 1))
    
    total_reward = 0
    done = False

    while not done:
        if np.random.rand() <= EPSILON:
            action = env.action_space.sample()
        else:
            q_values = model.predict(state, verbose=0) 
            action = np.argmax(q_values[0])

        next_state_raw, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        next_state = preprocess(next_state_raw)
        next_state = np.reshape(next_state, (1, 84, 84, 1))
        total_reward += reward

        replay_buffer.add(state, action, reward, next_state, done)

        if len(replay_buffer) >= BATCH_SIZE:
            minibatch = replay_buffer.sample(BATCH_SIZE)
            states_batch = np.vstack([x[0] for x in minibatch])
            actions_batch = np.array([x[1] for x in minibatch])
            rewards_batch = np.array([x[2] for x in minibatch])
            next_states_batch = np.vstack([x[3] for x in minibatch])
            dones_batch = np.array([x[4] for x in minibatch])
            
            targets = model.predict(states_batch, verbose=0)
            next_q_values = model.predict(next_states_batch, verbose=0)
            
            for i in range(BATCH_SIZE):
                if dones_batch[i]:
                    targets[i][actions_batch[i]] = rewards_batch[i]
                else:
                    targets[i][actions_batch[i]] = rewards_batch[i] + GAMMA * np.amax(next_q_values[i])
            
            model.fit(states_batch, targets, batch_size=BATCH_SIZE, verbose=0)
        
        state = next_state

    rewards_history.append(total_reward)
    
    if EPSILON > EPSILON_MIN:
        EPSILON *= EPSILON_DECAY
        
    print(f"Episódio: {episode + 1}/{EPISODES} | Recompensa: {total_reward} | Epsilon: {EPSILON:.2f}")

    # Salvamento Local Automático
    if (episode + 1) % 2 == 0:
        Path("./modelos/thiago_silva").mkdir(parents=True, exist_ok=True)
        model.save(f"./modelos/thiago_silva/dqn_mspacman_checkpoint_{episode+1}.keras")
        print(f"-> Checkpoint do episódio {episode+1} salvo na pasta 'modelos'!")

env.close()

# Exibe o gráfico no final
plt.plot(rewards_history)
plt.xlabel("Episódio")
plt.ylabel("Reward")
plt.title("Evolução do Treinamento - Sra. Pac-Man")
plt.show()