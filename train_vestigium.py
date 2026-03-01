import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split
import time
import os

# Configuração de treinamento
DIRETORIO_DATASET = "./data/vestigium_dataset"
CAMINHO_SALVAMENTO = "vestigium_fase0_local.pth"
EPOCAS = 5
BATCH_SIZE = 16

def treinar_modelo():
    print("="*70)
    print("Vestigium - Treinamento de Classificador de Projéteis")
    print("="*70)
    
    if not os.path.exists(DIRETORIO_DATASET):
        print(f"[ERRO] Dataset não encontrado em: {DIRETORIO_DATASET}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Dispositivo: {device.type.upper()}")

    # Transformações de pré-processamento
    transformacoes = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    dataset_completo = datasets.ImageFolder(root=DIRETORIO_DATASET, transform=transformacoes)
    classes = dataset_completo.classes
    print(f"[INFO] Dataset carregado. Classes: {classes}")

    tamanho_treino = int(0.8 * len(dataset_completo))
    tamanho_val = len(dataset_completo) - tamanho_treino
    dataset_treino, dataset_val = random_split(dataset_completo, [tamanho_treino, tamanho_val])

    loader_treino = DataLoader(dataset_treino, batch_size=BATCH_SIZE, shuffle=True)
    
    # Instancia ResNet-18 com transfer learning
    modelo = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    # Congela parâmetros do modelo pré-treinado
    for param in modelo.parameters():
        param.requires_grad = False
    
    # Adapta camada final para número de classes
    modelo.fc = nn.Linear(modelo.fc.in_features, len(classes))
    modelo = modelo.to(device)
    
    criterio = nn.CrossEntropyLoss()
    otimizador = optim.Adam(modelo.fc.parameters(), lr=0.001)

    # Loop de treinamento
    tempo_inicial = time.time()
    for epoca in range(EPOCAS):
        modelo.train()
        perda_acumulada = 0.0
        
        for tensores, rotulos in loader_treino:
            tensores, rotulos = tensores.to(device), rotulos.to(device)
            otimizador.zero_grad()
            saidas = modelo(tensores)
            perda = criterio(saidas, rotulos)
            perda.backward()
            otimizador.step()
            perda_acumulada += perda.item()
            
        perda_media = perda_acumulada / len(loader_treino)
        print(f"[Época {epoca+1}/{EPOCAS}] Perda: {perda_media:.4f}")

    # Salva modelo treinado
    torch.save(modelo.state_dict(), CAMINHO_SALVAMENTO)
    tempo_final = time.time()
    
    print("="*70)
    print(f"[INFO] Treinamento concluído em {tempo_final - tempo_inicial:.2f} segundos.")
    print(f"[INFO] Modelo salvo em: {CAMINHO_SALVAMENTO}")
    print("="*70)

if __name__ == "__main__":
    treinar_modelo()