import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import os

# --- 1. Veri Hazırlığı ---
print("Loading data...")
# Veri setinin yolunu projenin yapısına göre ayarla
ratings_path = 'data/ml-latest-small/ratings.csv'
movies_path = 'data/ml-latest-small/movies.csv'

if not os.path.exists(ratings_path):
    print(f"Error: {ratings_path} not found. Please check the path.")
    exit()

ratings = pd.read_csv(ratings_path)
movies = pd.read_csv(movies_path)

# Kullanıcı ve Film ID'lerini 0'dan başlayan indekslere çevir
user_encoder = LabelEncoder()
movie_encoder = LabelEncoder()
ratings['user_idx'] = user_encoder.fit_transform(ratings['userId'])
ratings['movie_idx'] = movie_encoder.fit_transform(ratings['movieId'])

num_users = len(user_encoder.classes_)
num_movies = len(movie_encoder.classes_)

# Eğitim ve test verisini ayır
train_data, test_data = train_test_split(ratings, test_size=0.2, random_state=42)

# --- 2. Two-Tower Model Mimarisi ---
class TwoTowerModel(nn.Module):
    def __init__(self, num_users, num_movies, embedding_dim=32):
        super(TwoTowerModel, self).__init__()
        # Kullanıcı Kulesi
        self.user_tower = nn.Sequential(
            nn.Embedding(num_users, embedding_dim),
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU()
        )
        # Film Kulesi
        self.movie_tower = nn.Sequential(
            nn.Embedding(num_movies, embedding_dim),
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU()
        )

    def forward(self, user_ids, movie_ids):
        user_embedding = self.user_tower(user_ids)
        movie_embedding = self.movie_tower(movie_ids)
        # İki vektörün nokta çarpımı (benzerlik skoru)
        return (user_embedding * movie_embedding).sum(dim=1)

# Modeli başlat
model = TwoTowerModel(num_users, num_movies)
optimizer = optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss() # Puan tahmini için Hata Kareler Ortalaması

# --- 3. Modeli Eğit ---
print("Training Two-Tower Model...")
epochs = 5
batch_size = 256

for epoch in range(epochs):
    model.train()
    total_loss = 0
    
    # Basit mini-batch eğitimi
    for i in range(0, len(train_data), batch_size):
        batch = train_data.iloc[i:i+batch_size]
        
        user_ids = torch.LongTensor(batch['user_idx'].values)
        movie_ids = torch.LongTensor(batch['movie_idx'].values)
        ratings_true = torch.FloatTensor(batch['rating'].values)
        
        optimizer.zero_grad()
        predictions = model(user_ids, movie_ids)
        loss = loss_fn(predictions, ratings_true)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_data):.4f}")

# --- 4. Öneri Üretme ---
def recommend_movies(user_id, top_k=10):
    model.eval()
    
    # Kullanıcının veri setindeki indeksini bul
    if user_id not in user_encoder.classes_:
        print("User not found in dataset.")
        return
    
    user_idx = user_encoder.transform([user_id])[0]
    user_tensor = torch.LongTensor([user_idx])
    
    # Tüm filmleri temsil eden bir tensör oluştur
    all_movie_tensors = torch.LongTensor(np.arange(num_movies))
    
    with torch.no_grad():
        # Kullanıcı için tüm filmlerin skorlarını hesapla
        user_emb = model.user_tower(user_tensor)
        movie_embs = model.movie_tower(all_movie_tensors)
        scores = (user_emb * movie_embs).sum(dim=1)
    
    # En yüksek skorlu filmleri seç
    top_scores, top_indices = torch.topk(scores, top_k)
    
    # İndeksleri gerçek film ID'lerine çevir
    top_movie_ids = movie_encoder.inverse_transform(top_indices.numpy())
    
    # Film isimlerini bul
    recommended_movies = movies[movies['movieId'].isin(top_movie_ids)]['title'].tolist()
    
    print(f"\nTop {top_k} recommendations for User {user_id}:")
    for i, title in enumerate(recommended_movies):
        print(f"{i+1}. {title}")

# Örnek: Kullanıcı 1 için öneri yap
recommend_movies(user_id=1, top_k=5)