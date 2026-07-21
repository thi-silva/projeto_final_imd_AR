import gymnasium as gym
import ale_py
import numpy as np
import cv2
from tensorflow.keras.models import load_model

gym.register_envs(ale_py)

def preprocess(frame):
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    frame = cv2.resize(frame, (84, 84))
    return frame / 255.0

# Altere o número do checkpoint aqui se quiser testar outro!
modelo_salvo = r"modelos\thiago_silva\dqn_mspacman_init_3000ep.keras"

print("Carregando o cérebro da Sra. Pac-Man...")
model = load_model(modelo_salvo)

# render_mode="human" abre a janela clássica do jogo!
env = gym.make("ALE/MsPacman-v5", render_mode="human")
state_raw, info = env.reset()

done = False
total_reward = 0

print("Assistindo...")
while not done:
    state = preprocess(state_raw)
    state = np.reshape(state, (1, 84, 84, 1))
    
    q_values = model.predict(state, verbose=0)
    action = np.argmax(q_values[0])
    
    state_raw, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    total_reward += reward

print(f"Fim de jogo! Pontuação: {total_reward}")
env.close()