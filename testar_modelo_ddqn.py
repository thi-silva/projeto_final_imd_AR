import gymnasium as gym
import ale_py
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, Dense, Flatten, Add, Subtract, Lambda
from tensorflow.keras.models import Model
from collections import deque

# 1. Registra os jogos no Gym
gym.register_envs(ale_py)

# 2. Pré-processamento exato do treino
def preprocess_frame(frame):
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    frame = cv2.resize(frame, (84, 84))
    return (frame / 255.0).astype(np.float32)

# ==========================================
# 3. RECRIANDO A NOVA ARQUITETURA DUELING DDQN
# ==========================================
def build_dueling_dqn(input_shape, action_space):
    inputs = Input(shape=input_shape)

    # Camadas Convolucionais para enxergar o jogo
    x = Conv2D(32, (8, 8), strides=4, activation="relu")(inputs)
    x = Conv2D(64, (4, 4), strides=2, activation="relu")(x)
    x = Conv2D(64, (3, 3), strides=1, activation="relu")(x)
    x = Flatten()(x)

    # Divisão Dueling: Fluxo de Valor (Value)
    value_fc = Dense(512, activation="relu")(x)
    value = Dense(1)(value_fc)

    # Divisão Dueling: Fluxo de Vantagem (Advantage)
    advantage_fc = Dense(512, activation="relu")(x)
    advantage = Dense(action_space)(advantage_fc)

    # Junção Estável: Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
    mean_advantage = Lambda(lambda x: tf.reduce_mean(x, axis=1, keepdims=True))(advantage)
    centered_advantage = Subtract()([advantage, mean_advantage])
    outputs = Add()([value, centered_advantage])

    model = Model(inputs=inputs, outputs=outputs)
    return model

# ==========================================
# 4. CARREGAR AMBIENTE E PESOS
# ==========================================
# render_mode="human" abre a janela verdadeira do jogo no Windows!
env_test = gym.make("ALE/MsPacman-v5", render_mode="human")
action_space_size = int(env_test.action_space.n)

print("Recriando a arquitetura Double Dueling DQN (4 frames)...")
model = build_dueling_dqn((84, 84, 4), action_space_size)

# O "r" antes das aspas impede o erro do \d no Windows
modelo_salvo = r"modelos\thiago_silva\dueling_ddqn_mspacman_ep4500.weights.h5"

print("Carregando os pesos do modelo...")
model.load_weights(modelo_salvo)
print("Pesos carregados com sucesso!")

# ==========================================
# 5. LAÇO DO JOGO NO WINDOWS
# ==========================================
state_raw, info = env_test.reset()

# Prepara a Fila de 4 Frames iniciais
state_deque = deque(maxlen=4)
frame_inicial = preprocess_frame(state_raw)
for _ in range(4):
    state_deque.append(frame_inicial)

done = False
total_reward = 0

print("Assistindo a Sra. Pac-Man jogar com a inteligência do Double Dueling DQN...")

while not done:
    # 1. Empilha os 4 últimos frames para formar o input (1, 84, 84, 4)
    state_stacked = np.stack(state_deque, axis=-1)
    state_input = np.expand_dims(state_stacked, axis=0)

    # 2. Escolha do movimento (100% explotação)
    q_values = model.predict(state_input, verbose=0)
    action = np.argmax(q_values[0])

    # 3. Executa o movimento no jogo
    state_raw, reward, terminated, truncated, info = env_test.step(action)
    done = terminated or truncated
    total_reward += reward

    # 4. Atualiza a fila de frames com o novo frame
    next_frame = preprocess_frame(state_raw)
    state_deque.append(next_frame)

print(f"Fim de jogo! Pontuação final conquistada pela IA: {total_reward}")
env_test.close()