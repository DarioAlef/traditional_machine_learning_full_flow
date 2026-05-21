# Fashion MNIST Classifier

Este projeto explora todo o conhecimento de Machine Learning clássico no dataset [Fashion MNIST](https://github.com/zalandoresearch/fashion-mnist).

## Modelos Disponíveis

Temos três abordagens diferentes implementadas:

- **XGBoost**: `python main_xgboost.py`
- **CNN Customizada**: `python main_cnn.py`
- **ResNet-18**: `python main_resnet.py`

## Como Executar

1. Inicie o servidor MLflow para acompanhar as métricas:
   ```bash
   docker compose up -d
   ```
2. Ative o ambiente virtual (se ainda não estiver ativo):
   ```bash
   source .venv/bin/activate
   ```
3. Rode o modelo desejado (exemplo com a ResNet):
   ```bash
   python main_resnet.py
   ```
4. Acesse o MLflow no navegador para ver os resultados e a matriz de confusão:
   http://localhost:5000
