# Face Landmarker - CIAg

Uma aplicação web em tempo real para detecção de landmarks faciais usando **MediaPipe Face Landmarker** e **Flask**, desenvolvida para a aula de Computer Vision do Synapse e (CIAg).

![Face Landmarker Demo](https://img.shields.io/badge/Status-Funcionando-brightgreen)
![Python](https://img.shields.io/badge/Python-3.7+-blue)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-orange)
![Flask](https://img.shields.io/badge/Flask-3.0+-red)

## Funcionalidades

- **Detecção de múltiplas faces**: Até **10 faces simultaneamente**
- **Face landmarker em tempo real**: Usando MediaPipe Face Landmarker
- **Landmarks detalhados**: Contornos faciais, íris e malha facial
- **FPS counter**: Monitoramento de performance em tempo real
- **Controles por teclado**: Atalhos para melhor experiência
- **Interface responsiva**: Funciona em desktop e mobile

## Tecnologias Utilizadas

- **Backend**: Python 3.7+, Flask, MediaPipe Tasks
- **Frontend**: HTML5, CSS3, JavaScript ES6  
- **Computer Vision**: MediaPipe Face Landmarker
- **Streaming**: MJPEG over HTTP

## Pré-requisitos

- Python 3.7 ou superior
- Webcam funcionando
- Navegador web moderno (Chrome, Firefox, Safari, Edge)
- Sistema operacional: Linux, macOS, Windows

## Instalação

### 1. Clone ou baixe o projeto

```bash
git clone [URL_DO_PROJETO]
cd AULA6-faceLandmarkers
```

### 2. Instale as dependências

```bash
pip install -r requirements.txt
```

### 3. Verifique a estrutura do projeto

```
face_landmarker/
├── face_inference.py      # Aplicação principal
├── start_app.sh          # Script de inicialização
├── requirements.txt      # Dependências
├── templates/
│   └── index.html       # Interface web
└── static/              # Recursos estáticos
```

## Como Usar

### Método 1: Script de inicialização (Recomendado)

```bash
./start_app.sh
```

### Método 2: Diretamente

```bash
python3 face_inference.py
```

### Método 3: Via Flask

```bash
python -m flask --app face_inference run --host=0.0.0.0 --port=5000
```

## Controles

- **F**: Alternar tela cheia
- **R**: Recarregar página
- **ESC**: Sair da tela cheia

## Recursos Detectados

- **Contornos faciais**: Outline da face
- **Íris**: Detecção dos olhos com precisão
- **Landmarks**: 468 pontos de referência facial
- **Múltiplas faces**: Até 10 faces simultâneas

