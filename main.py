problemli_frame=[]
import os
os.environ["ARC_API_KEY"] = "xxxxxxx"
import arc_agi
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import deque
import random
import matplotlib.pyplot as plt
import os
import pickle
from datetime import datetime
import arc_agi
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import random
# @title The RepresentaionNetwork
class RepresentationNetwork(nn.Module):
    """Görsel → Gizli durum
    Girdi: (batch, 1, 64, 64) - 64x64 oyun ekranı
    Çıktı: (batch, 256) - Gizli durum vektörü
                        AĞ 1
    Görüntü ─────────────────► Gizli durum (256)
                           │
                           │
            ┌──────────────┼──────────────┐
            ↓              ↓              ↓
        AĞ 3           MCTS          AĞ 2
    (Prediction)    (Arama ağacı)   (Dynamics)
            │              │              │
            ↓              ↓              ↓
    Politika+Değer    En iyi aksiyon   Yeni durum+Ödül
    """
    def __init__(self):
        super().__init__()
        # KATMAN 1: Convolution
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)    # 1 kanal → 32 kanal
        # KATMAN 2: Pooling
        self.pool = nn.MaxPool2d(2)                     # Boyutu yarıya indir

        # KATMAN 3: Convolution
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)    # 32 → 64 kanal
        # KATMAN 4: Pooling (yukarıdaki aynı pool)

        # KATMAN 5: Convolution
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)   # 64 → 128 kanal
        # KATMAN 6: Pooling (yukarıdaki aynı pool)

        # KATMAN 7: Fully Connected
        self.fc = nn.Linear(8192, 256)                  # 8192 → 256

    def forward(self, frame):
        # frame: (batch, 1, 64, 64)
        x = self.pool(F.relu(self.conv1(frame)))   # (batch, 32, 32, 32)
        x = self.pool(F.relu(self.conv2(x)))       # (batch, 64, 16, 16)
        x = self.pool(F.relu(self.conv3(x)))       # (batch, 128, 8, 8)
        # 128 × 8 × 8 = 8192
        x = x.view(x.size(0), -1)                  # Düzleştir: (batch, 8192)
        return self.fc(x)                          # (batch, 256)
# @title  The Worl Model Network
class WorldModelNetwork(nn.Module):
    """
    ORTAK DİNAMİK AĞI (Dynamics Network)

    NE YAPAR?
    - Gizli durum ve aksiyonu alır
    - Ortamda bu aksiyonu alınca NE OLACAĞINI tahmin eder
    - Çıktı: Yeni gizli durum + Alınacak ödül

    NEDEN VAR?
    - Oyunun kurallarını ÖĞRENİR (model-based RL)
    - Gerçek oyun motoru olmadan "zihinde" simülasyon yapmayı sağlar

    GİRİŞ:
    - hidden_state: (batch, 256) - Ağ 1'den veya önceki dynamics'ten gelen durum
    - action_onehot: (batch, 4) - Hangi aksiyon alındı (one-hot encode edilmiş)

    ÇIKTI:
    - next_hidden: (batch, 256) - Aksiyon sonrası oluşacak yeni gizli durum
    - reward: (batch, 1) - Bu aksiyondan alınacak ödül (-1 ile +1 arası)

    MCTS ──► AĞ 2 ──► Yeni Durum ──► AĞ 3
              │
              └──► Ödül ──► ÖĞRENME (Loss)
    """

    def __init__(self,action_size):
        super().__init__()

        # KATMAN 1: Birleştirilmiş girdiyi işleyen gizli katman
        # Girdi: 256 (gizli durum) + 4 (aksiyon) = 260 boyut
        # Çıktı: 512 boyut (ara temsil)
        self.fc1 = nn.Linear(256 + action_size, 512)

        # KATMAN 2: Çıktı katmanı
        # Girdi: 512 boyut
        # Çıktı: 256 (yeni gizli durum) + 1 (ödül) = 257 boyut
        self.fc2 = nn.Linear(512, 256 + 1)

    def forward(self, hidden_state, action_onehot):
        """
        İLERİ BESLEME (Forward Pass)

        Adım adım işleyiş:
        1. Gizli durum ve aksiyonu birleştir (concat)
        2. Birinci gizli katmandan geçir + ReLU aktivasyonu
        3. İkinci katmandan geçir
        4. Çıktıyı parçala: (yeni gizli durum, ödül)
        5. Ödülü tanh ile -1/+1 arasına sıkıştır
        """

        # ADIM 1: Gizli durum ve aksiyonu birleştir
        # hidden_state: (batch, 256)
        # action_onehot: (batch, 4)
        # x: (batch, 260)
        x = torch.cat([hidden_state, action_onehot], dim=-1)

        # ADIM 2: Birinci katman + ReLU aktivasyonu
        # ReLU: Negatif sayıları 0 yapar, pozitifleri olduğu gibi bırakır
        # x: (batch, 512)
        x = F.relu(self.fc1(x))

        # ADIM 3: İkinci katman (doğrusal dönüşüm)
        # output: (batch, 257)
        output = self.fc2(x)

        # ADIM 4: Çıktıyı parçalara ayır
        # İlk 256 sayı: Yeni gizli durum
        # Son 1 sayı: Ödül
        next_hidden = output[:, :256]      # (batch, 256)
        reward = output[:, 256:257]        # (batch, 1)

        # ADIM 5: Ödülü -1 ile +1 arasına sıkıştır
        # tanh: hiperbolik tanjant fonksiyonu
        # -∞ → -1, 0 → 0, +∞ → +1
        reward = torch.tanh(reward)

        return next_hidden, reward
# @title The DecisionNetwork
class DecisionNetwork(nn.Module):
    """
    TAHMİN AĞI (Prediction Network)

    NE YAPAR?
    - Gizli durumu alır
    - Bu durumda NE YAPILMASI GEREKTİĞİNİ (politika) söyler
    - Bu durumun NE KADAR İYİ OLDUĞUNU (değer) söyler

    NEDEN VAR?
    - MuZero'nun "karar verici" parçasıdır
    - MCTS'ye başlangıç tahminleri sağlar
    - Öğrenme için hedef değerleri üretir

    GİRİŞ:
    - hidden_state: (batch, 256) - Ağ 1'den veya Ağ 2'den gelen gizli durum

    ÇIKTI:
    - policy: (batch, action_size) - Her aksiyonun olasılığı (softmax ile)
    - value: (batch, 1) - Bu durumun değeri (-1 ile +1 arası, tanh ile)
    """

    def __init__(self, action_size):
        super().__init__()

        # KATMAN 1: Politika çıkışı (hangi aksiyonu seçmeli?)
        # Girdi: 256 → Çıktı: action_size (4)
        self.policy = nn.Linear(256, action_size)

        # KATMAN 2: Değer çıkışı (bu durum ne kadar iyi?)
        # Girdi: 256 → Çıktı: 1
        self.value = nn.Linear(256, 1)

    def forward(self, hidden_state):
        """
        İLERİ BESLEME (Forward Pass)

        Adım adım işleyiş:
        1. Gizli durumdan politika olasılıklarını hesapla
        2. Gizli durumdan değeri hesapla
        3. Politikayı softmax ile olasılık dağılımına çevir
        4. Değeri tanh ile -1/+1 arasına sıkıştır
        """

        # ADIM 1: Politika hesaplama
        # Linear katmandan geçir
        # policy_logits: (batch, 4) - ham skorlar (logit)
        policy_logits = self.policy(hidden_state)

        # ADIM 2: Değer hesaplama
        # Linear katmandan geçir
        # value_raw: (batch, 1) - ham değer
        value_raw = self.value(hidden_state)

        # ADIM 3: Politikayı olasılık dağılımına çevir
        # softmax: Tüm olasılıkların toplamı = 1 olur
        # Örnek: [2.0, 1.0, 0.5, 0.1] → [0.52, 0.26, 0.16, 0.06]
        policy = F.softmax(policy_logits, dim=-1)

        # ADIM 4: Değeri -1 ile +1 arasına sıkıştır
        # tanh: hiperbolik tanjant
        # Örnek: 5.0 → 0.999,  -3.0 → -0.995
        value = torch.tanh(value_raw)

        return policy, value      

class AI_AGENT(nn.Module):

    def __init__(self):
        super().__init__()
        self.adım=0
        # AĞ 1: Representation Network (Görsel → Gizli durum)
        self.representaion_network=RepresentationNetwork()

        # AĞ 2: World Model Network (sonradan oluşturulacak)
        self.worl_model_network=None

        # AĞ 3: Decision Network (sonradan oluşturulacak)
        self.decision_network=None

        # Diğer değişkenler
        self.action_size = None
        self.actions_list = None
        self.game = None
        self.frame = None
        self.memory = deque(maxlen=100000)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=0.001)
        self.last_levels = 0
        
        # Kayıt için değişkenler
        self.frame_history = []  # Frame'leri kaydetmek için
        self.frame_count = 0
        self.save_dir = f"training_records_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(self.save_dir, exist_ok=True)
        
        # Alt klasörleri oluştur
        self.frames_dir = os.path.join(self.save_dir, "frames")
        self.models_dir = os.path.join(self.save_dir, "models")
        self.memory_dir = os.path.join(self.save_dir, "memory")
        
        os.makedirs(self.frames_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.memory_dir, exist_ok=True)
        
        # Explorer
        self.action_counter = 0
        self.total_actions_taken = 0
        self.exploration_steps = 100

        # Loss değeleri
        self.policy_loss=None
        self.value_loss=None
        self.reward_loss=None

        # Kayıt için log dosyası
        self.log_file = open(os.path.join(self.save_dir, "training_log.txt"), "w")
        self.log_file.write(f"Training started at: {datetime.now()}\n")
        self.log_file.write("="*50 + "\n")
        self.log_file.write(f"Frames directory: {self.frames_dir}\n")
        self.log_file.write(f"Models directory: {self.models_dir}\n")
        self.log_file.write(f"Memory directory: {self.memory_dir}\n")
        self.log_file.write("="*50 + "\n")

    def represent(self, frame):
       return self.representaion_network(frame)

    def forward(self, frame):
        hidden = self.represent_network(frame)
        policy, value = self.decision_network(hidden)
        return policy, value

    def perceive(self, environment):
        """Oyunu algıla ve ağları aksiyon boyutuna göre oluştur"""
        self.game = environment
        self.obs = self.game.reset()
        self.frame = np.array(self.obs.frame, dtype=np.uint8)
        self.actions_list = list(self.game.action_space)
        self.action_size = len(self.actions_list)
        
        print(np.array(self.obs.frame).shape)

        self.worl_model_network=WorldModelNetwork(self.action_size)
        self.decision_network=DecisionNetwork(self.action_size)

        print(f"✅ Networkler Hazır!")
        print(f"   Frame: {self.frame.shape}")
        print(f"   Aksiyonlar: {self.actions_list} ({self.action_size} adet)")
        print(f"📁 Kayıtlar '{self.save_dir}' klasörüne yapılacak")
        print(f"   - Frames: {self.frames_dir}")
        print(f"   - Models: {self.models_dir}")
        print(f"   - Memory: {self.memory_dir}")

        return self

    def compute_reward(self, obs):
        """Ödül hesapla"""
        reward = -0.05

        if obs.levels_completed > self.last_levels:
            reward += 10.0
            print(f"🎉 LEVEL COMPLETED!")
            self.log_file.write(f"Step {self.adım}: LEVEL COMPLETED! Reward: {reward}\n")

        if obs.state == "FINISHED":
            reward += 50.0
            print(f"🏆 GAME FINISHED!")
            self.log_file.write(f"Step {self.adım}: GAME FINISHED! Total Reward: {reward}\n")

        self.last_levels = obs.levels_completed
        return reward

    def store_experience_to_memory(self, frame, action, reward, next_frame, done):
        """Deneyimi kaydet"""
        self.memory.append({
            'frame': frame,
            'action': action,
            'reward': reward,
            'next_frame': next_frame,
            'done': done
        })

    def save_frame(self, frame, action=None, reward=None, step=None):
        """Frame'i frames klasörüne kaydet (göstermeden)"""
        try:
            # Frame'i düzenle
            if len(frame.shape) == 3 and frame.shape[0] == 1:
                frame_to_save = frame.squeeze(0)
            elif len(frame.shape) == 3 and frame.shape[0] == 6:
                frame_to_save = frame[5]  # Son kanalı al
            else:
                frame_to_save = frame

            # Frame'i numpy array'e çevir
            if isinstance(frame_to_save, torch.Tensor):
                frame_to_save = frame_to_save.cpu().numpy()
            
            # Normalize et
            if frame_to_save.max() > 1.0:
                frame_to_save = frame_to_save / 255.0
            
            # Frame'i frames klasörüne kaydet
            frame_filename = os.path.join(self.frames_dir, f"step_{step:06d}.png")
            plt.figure(figsize=(6,6))
            plt.imshow(frame_to_save, cmap='viridis')
            plt.axis('off')
            
            # Başlık ekle
            if action is not None:
                plt.title(f"Step: {step}, Action: {action}, Reward: {reward:.2f}", fontsize=10)
            
            plt.savefig(frame_filename, dpi=100, bbox_inches='tight')
            plt.close()
            
            # Log'a ekle
            self.log_file.write(f"Step {step}: Frame saved to {frame_filename}\n")
            
        except Exception as e:
            print(f"Frame kaydedilemedi: {e}")

    def learn_from_experience_from_memory(self, batch_size=16):
        """Batch halinde öğrenme (çok daha verimli)"""
        if len(self.memory) < batch_size:
            return 0.0

        batch = random.sample(self.memory, batch_size)

        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []

        for exp in batch:
            state = exp['frame']
            if isinstance(state, np.ndarray):
                state = torch.tensor(state, dtype=torch.float32)
            if state.dim() == 3:
                state = state.unsqueeze(1)
            elif state.dim() == 2:
                state = state.unsqueeze(0).unsqueeze(0)
            states.append(state)

            next_state = exp['next_frame']
            if isinstance(next_state, np.ndarray):
                next_state = torch.tensor(next_state, dtype=torch.float32)
            if next_state.dim() == 3:
                next_state = next_state.unsqueeze(1)
            elif next_state.dim() == 2:
                next_state = next_state.unsqueeze(0).unsqueeze(0)
            next_states.append(next_state)

            actions.append(exp['action'])
            rewards.append(exp['reward'])
            dones.append(exp['done'])

        states = torch.cat(states, dim=0)
        next_states = torch.cat(next_states, dim=0)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
        dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(1)

        hidden = self.representaion_network(states)
        next_hidden = self.representaion_network(next_states)

        _, value = self.decision_network(hidden)
        _, next_value = self.decision_network(next_hidden)

        target_values = rewards + 0.97 * next_value * (1 - dones)

        action_indices = [self.actions_list.index(a) for a in actions]
        action_onehots = F.one_hot(torch.tensor(action_indices), self.action_size).float()

        _, predicted_rewards = self.worl_model_network(hidden.detach(), action_onehots)

        value_loss = F.mse_loss(value, target_values)
        reward_loss = F.mse_loss(predicted_rewards, rewards)

        policy_targets = F.one_hot(torch.tensor(action_indices), self.action_size).float()
        policy, _ = self.decision_network(hidden)
        policy_loss = F.cross_entropy(policy, policy_targets)

        total_loss = value_loss + reward_loss + policy_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        self.value_loss = value_loss.item()
        self.reward_loss = reward_loss.item()
        self.policy_loss = policy_loss.item()

        return total_loss.item()

    def act(self, frame):
        """Frame alır → aksiyon döndürür"""
        if self.total_actions_taken < self.exploration_steps:
            action = self.actions_list[self.action_counter % self.action_size]
            self.action_counter += 1
            self.total_actions_taken += 1
            return action
            
        if isinstance(frame, np.ndarray):
            frame = torch.tensor(frame, dtype=torch.float32)

        if frame.dim() == 3:
            frame = frame.unsqueeze(1)
            
        hidden_state = self.represent(frame)
        policy, _ = self.decision_network(hidden_state)
        action_index = torch.argmax(policy, dim=-1).item()
        
        return self.actions_list[action_index]

    def save_model(self, step):
        """Modeli models klasörüne kaydet"""
        model_path = os.path.join(self.models_dir, f"model_step_{step:06d}.pth")
        torch.save({
            'step': step,
            'model_state_dict': self.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'action_size': self.action_size,
            'actions_list': self.actions_list,
            'value_loss': self.value_loss,
            'reward_loss': self.reward_loss,
            'policy_loss': self.policy_loss,
        }, model_path)
        print(f"💾 Model saved: {model_path}")
        self.log_file.write(f"Model saved at step {step}: {model_path}\n")
        
        # Memory'yi memory klasörüne kaydet
        memory_path = os.path.join(self.memory_dir, f"memory_step_{step:06d}.pkl")
        with open(memory_path, 'wb') as f:
            pickle.dump(list(self.memory), f)
        print(f"💾 Memory saved: {memory_path}")
        self.log_file.write(f"Memory saved at step {step}: {memory_path}\n")

    def play_and_learn(self, steps=100, save_interval=50):
        """Oyna ve öğren"""
        print(f"🎮 Training started - {steps} steps")
        print(f"📁 Saving every {save_interval} steps")
        print(f"📁 Directory structure:")
        print(f"   {self.save_dir}/")
        print(f"   ├── frames/    (frame images)")
        print(f"   ├── models/    (model checkpoints)")
        print(f"   ├── memory/    (experience buffers)")
        print(f"   └── training_log.txt")
        print("-"*60)

        for step in range(steps):
            current_frame = self.frame.copy()
            
            # Aksiyon seç
            action = self.act(current_frame)
            
            # Oyunu ilerlet
            self.obs = self.game.step(action)
            if self.obs.state == "GAME_OVER":
                self.obs = self.game.reset()
                continue
                
            self.adım = self.adım + 1
            next_frame = np.array(self.obs.frame, dtype=np.uint8)
            
            if next_frame.shape == (6, 64, 64):
                next_frame = next_frame[5]
                next_frame = np.expand_dims(next_frame, axis=0)

            reward = self.compute_reward(self.obs)
            done = (self.obs.state == "FINISHED")

            if self.adım % save_interval == 0:
                # Frame'i frames klasörüne kaydet (gösterme)
                self.save_frame(current_frame, action, reward, self.adım)
                # Hafızaya kaydet
                self.store_experience_to_memory(current_frame, action, reward, next_frame, done)

            # Öğren
            loss = self.learn_from_experience_from_memory()

            # Frame'i güncelle
            self.frame = next_frame

            # Durumu göster
            if self.adım % 10 == 0 or self.adım == 1:
                if self.value_loss is not None and self.reward_loss is not None and self.policy_loss is not None:
                    print(f"Step {self.adım:4d} | V:{self.value_loss:7.3f} | R:{self.reward_loss:7.3f} | P:{self.policy_loss:7.3f} | Reward:{reward:7.2f}")
                    self.log_file.write(f"Step {self.adım:4d} | V:{self.value_loss:7.3f} | R:{self.reward_loss:7.3f} | P:{self.policy_loss:7.3f} | Reward:{reward:7.2f}\n")
                else:
                    print(f"Step {self.adım:4d} | Reward:{reward:7.2f} | Loss: Initializing...")
                    self.log_file.write(f"Step {self.adım:4d} | Reward:{reward:7.2f} | Loss: Initializing...\n")

            # Modeli ve memory'i kaydet (models ve memory klasörlerine)
            if self.adım % save_interval == 0:
                self.save_model(self.adım)

            if done:
                print("🎮 GAME FINISHED!")
                self.log_file.write("🎮 GAME FINISHED!\n")
                break

        # Son modeli ve tüm kayıtları kaydet
        self.save_model(self.adım)
        self.log_file.write(f"\nTraining completed at: {datetime.now()}\n")
        self.log_file.write(f"Total steps: {self.adım}\n")
        self.log_file.close()
        
        print(f"\n✅ Training completed!")
        print(f"📁 All records saved in: {self.save_dir}")
        print(f"   - Frames: {self.frames_dir}/")
        print(f"   - Models: {self.models_dir}/")
        print(f"   - Memory: {self.memory_dir}/")
        print(f"   - Log: {self.save_dir}/training_log.txt")
        
        # Klasör yapısını göster
        print(f"\n📁 Directory structure:")
        print(f"   {self.save_dir}/")
        print(f"   ├── frames/    ({len(os.listdir(self.frames_dir))} files)")
        print(f"   ├── models/    ({len(os.listdir(self.models_dir))} files)")
        print(f"   ├── memory/    ({len(os.listdir(self.memory_dir))} files)")
        print(f"   └── training_log.txt")

# KULLANIM:
if __name__ == "__main__":
    import arc_agi

    agent = AI_AGENT()
    env = arc_agi.Arcade().make("ls20")

    agent.perceive(env)
    agent.play_and_learn(steps=100000, save_interval=5000)
