# ==============================================================================
# Vestigium - Classificação de Projéteis por Análise Computacional de Imagens
# Módulo de Inferência (Fase 0)
# ==============================================================================
# Processamento e classificação de imagens de munição utilizando rede neural
# convolucional (ResNet-18) pré-treinada.

import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
from PIL import Image
import sys
import os

def carregar_modelo(caminho_pesos, num_classes):
    """Carrega modelo ResNet-18 pré-treinado com pesos salvos.
    
    Args:
        caminho_pesos (str): Caminho para arquivo com pesos do modelo (.pth)
        num_classes (int): Número de classes para classificação
        
    Returns:
        modelo: ResNet-18 em modo de inferência
    """
    print("[INFO] Carregando modelo ResNet-18...")
    
    # Instancia arquitetura ResNet-18 sem pesos pré-treinados
    modelo = models.resnet18(weights=None)
    
    # Adapta camada final para número de classes
    num_features = modelo.fc.in_features
    modelo.fc = nn.Linear(num_features, num_classes)
    
    if not os.path.exists(caminho_pesos):
        print(f"[ERRO] Arquivo de pesos não encontrado: {caminho_pesos}")
        sys.exit(1)
    
    # Carrega pesos previamente treinados
    modelo.load_state_dict(torch.load(caminho_pesos, map_location=torch.device('cpu')))
    modelo.eval()  # Define modelo em modo de avaliação
    
    print("[INFO] Modelo carregado com sucesso.")
    return modelo

def processar_imagem(caminho_imagem):
    """Processa imagem e converte para tensor normalizado.
    
    Args:
        caminho_imagem (str): Caminho para imagem de entrada
        
    Returns:
        tensor: Imagem pré-processada como tensor PyTorch (batch_size=1)
    """
    if not os.path.exists(caminho_imagem):
        print(f"[ERRO] Arquivo de imagem não encontrado: {caminho_imagem}")
        sys.exit(1)

    # Leitura com OpenCV em formato BGR
    img_cv2 = cv2.imread(caminho_imagem)
    # Conversão para RGB (padrão para modelos treinados)
    img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    # Conversão para PIL Image
    img_pil = Image.fromarray(img_rgb)

    # Pipeline de pré-processamento (consistente com treinamento)
    transformacoes = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    tensor = transformacoes(img_pil).unsqueeze(0)
    return tensor

def obter_informacoes_calibre(indice_classe):
    """Retorna informações técnicas sobre o calibre classificado.
    
    Args:
        indice_classe (int): Rótulo de classe da predição
        
    Returns:
        dict: Informações do calibre (nome, características, exemplos de armas)
    """
    
    # Mapeamento de classes para especificações técnicas
    especificacoes = {
        0: {
            "calibre": "Classe 0 - Não classificado",
            "descricao": "Amostra não corresponde a nenhuma classe treinada.",
            "armamentos": "N/A"
        },
        1: {
            "calibre": "0.45 ACP (Automatic Colt Pistol)",
            "descricao": "Projétil de grande diâmetro, baixa velocidade, alto poder de parada.",
            "armamentos": "Colt M1911, Glock 21, HK USP45, Thompson Submachine Gun"
        },
        2: {
            "calibre": "12 Gauge (Espingarda)",
            "descricao": "Cartucho cilíndrico com estojo de plástico/latão. Projéteis múltiplos ou maciços.",
            "armamentos": "Remington 870, Mossberg 500, Benelli M4, Franchi SPAS-12"
        },
        3: {
            "calibre": "5.56x45mm NATO",
            "descricao": "Munição de rifle. Estojo cônico, ponta aguda, alta velocidade inicial.",
            "armamentos": "Plataforma AR-15, M4 Carbine, HK416, FN SCAR-L, IWI Tavor"
        },
        4: {
            "calibre": "9x19mm Parabellum",
            "descricao": "Munição de pistola de uso militar e policial. Desempenho balanceado.",
            "armamentos": "Glock 19, Beretta 92FS, CZ 75, Sig Sauer P320"
        }
    }
    
    return especificacoes.get(indice_classe, {"calibre": "Desconhecido", "descricao": "N/A", "armamentos": "N/A"})

# Main
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python vestigium.py <caminho_imagem>")
        sys.exit(1)

    caminho_imagem = sys.argv[1]
    arquivo_pesos = "vestigium_fase0.pth"
    
    # Carrega modelo com 5 classes
    modelo = carregar_modelo(arquivo_pesos, num_classes=5)
    
    # Processa imagem de entrada
    tensor_entrada = processar_imagem(caminho_imagem)
    
    # Realiza inferência
    with torch.no_grad():
        output = modelo(tensor_entrada)
        probabilidades = torch.nn.functional.softmax(output[0], dim=0)
        classe_predita = torch.argmax(probabilidades).item()
        confianca = probabilidades[classe_predita].item() * 100

    # Obtém informações do calibre predito
    info_calibre = obter_informacoes_calibre(classe_predita)

    print("\n" + "="*70)
    print("V E S T I G I U M - X A I | RELATÓRIO BALÍSTICO COMPUTACIONAL")
    print("="*70)
    print(f"Confiança da Predição : {confianca:.2f}%")
    print(f"Calibre Identificado  : {info_calibre['calibre']}")
    print(f"Características       : {info_calibre['descricao']}")
    print(f"Armamentos Exemplares : {info_calibre['armamentos']}")
    print("="*70 + "\n")