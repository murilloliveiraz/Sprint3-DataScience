import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import shapiro, probplot
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan

# Carregar o dataset
df = pd.read_csv('./train_energy_data.csv')

# Renomear colunas para evitar espaços
df = df.rename(columns={
    'Building Type': 'building_type',
    'Square Footage': 'square_footage',
    'Number of Occupants': 'num_occupants',
    'Appliances Used': 'appliances_used',
    'Average Temperature': 'avg_temperature',
    'Day of Week': 'day_of_week',
    'Energy Consumption': 'energy_consumption'
})

# Passo 1: Definição do Problema
print("Passo 1: Definição do Problema")
print("Variável alvo: energy_consumption (kWh/mês)")
print("Contexto: Prever o consumo mensal de energia em unidades hospitalares (ex.: clínicas, alas, UTIs) como insumo crítico para gestão de custos e eficiência.")

# Verificar tipos de dados e valores ausentes
print("\nVerificação de Dados:")
print("Tipos de dados:\n", df.dtypes)
print("Valores ausentes:\n", df.isna().sum())

# Converter colunas numéricas, tratando valores não numéricos
numeric_cols = ['square_footage', 'num_occupants', 'appliances_used', 'avg_temperature', 'energy_consumption']
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Tratar valores ausentes (imputar com média para colunas numéricas)
for col in numeric_cols:
    if df[col].isna().sum() > 0:
        df[col] = df[col].fillna(df[col].mean())
print("\nValores ausentes após tratamento:\n", df.isna().sum())

# Tratar variáveis categóricas (Building Type → dummies)
df = pd.get_dummies(df, columns=['building_type'], drop_first=True)
# Ignorar day_of_week (irrelevante para consumo mensal)
# Se dados forem diários, agregar para mensal (descomente se necessário):
# df['date'] = pd.date_range('2025-01-01', periods=len(df), freq='D')  # Simular data
# df = df.groupby(df['date'].dt.to_period('M')).agg({
#     'energy_consumption': 'sum',
#     'square_footage': 'mean',
#     'num_occupants': 'mean',
#     'appliances_used': 'mean',
#     'avg_temperature': 'mean',
#     'building_type_Commercial': 'max',
#     'building_type_Industrial': 'max'
# }).reset_index()

# Verificar tipos após conversão
print("\nTipos de dados após conversão e dummies:\n", df.dtypes)

# Passo 2: Hipóteses e Pressupostos
print("\nPasso 2: Validação dos Pressupostos")
print("Linearidade: Scatter plots entre variáveis independentes e energy_consumption.")
print("Homoscedasticidade: Teste Breusch-Pagan nos resíduos (p > 0.05).")
print("Normalidade: Teste Shapiro-Wilk e QQ-plot dos resíduos (p > 0.05).")

# Verificar linearidade com scatter plots
plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.scatter(df['square_footage'], df['energy_consumption'], alpha=0.5)
plt.xlabel('Área (m²)'); plt.ylabel('Consumo (kWh)')
plt.title('Linearidade: Área vs. Consumo')
plt.subplot(1, 3, 2)
plt.scatter(df['avg_temperature'], df['energy_consumption'], alpha=0.5)
plt.xlabel('Temperatura (°C)'); plt.ylabel('Consumo (kWh)')
plt.title('Linearidade: Temperatura vs. Consumo')
plt.subplot(1, 3, 3)
plt.scatter(df['num_occupants'], df['energy_consumption'], alpha=0.5)
plt.xlabel('Ocupantes'); plt.ylabel('Consumo (kWh)')
plt.title('Linearidade: Ocupantes vs. Consumo')
plt.tight_layout()
plt.savefig('linearity_check.png')
plt.close()

# Passo 3: Construção do Modelo Simples
X_simple = df[['avg_temperature']]
y = df['energy_consumption']
X_train, X_test, y_train, y_test = train_test_split(X_simple, y, test_size=0.2, random_state=42)
model_simple = LinearRegression()
model_simple.fit(X_train, y_train)
y_pred_simple = model_simple.predict(X_test)
print("\nPasso 3: Regressão Linear Simples")
print("Modelo treinado com avg_temperature como preditor.")

# Passo 4: Interpretação dos Coeficientes
print("\nPasso 4: Interpretação dos Coeficientes")
print(f"Intercepto: {model_simple.intercept_:.2f} kWh (consumo base sem considerar temperatura)")
print(f"Inclinação: {model_simple.coef_[0]:.2f} kWh/°C (aumento no consumo por grau de temperatura)")
print(f"Interpretação: O consumo base é {model_simple.intercept_:.2f} kWh. Cada aumento de 1°C na temperatura média aumenta o consumo em {model_simple.coef_[0]:.2f} kWh, devido ao maior uso de ar-condicionado/aquecimento em unidades hospitalares.")

# Passo 5: Avaliação do Modelo Simples
r2_simple = r2_score(y_test, y_pred_simple)
rmse_simple = np.sqrt(mean_squared_error(y_test, y_pred_simple))
print("\nPasso 5: Avaliação do Modelo Simples")
print(f"R²: {r2_simple:.2f} (proporção da variância explicada)")
print(f"RMSE: {rmse_simple:.2f} kWh (erro médio nas previsões)")

# Passo 6: Expansão para Regressão Múltipla
feature_cols = ['square_footage', 'avg_temperature', 'num_occupants', 'appliances_used'] + \
               [col for col in df.columns if col.startswith('building_type_')]
X_multi = df[feature_cols]
X_train_multi, X_test_multi, y_train_multi, y_test_multi = train_test_split(X_multi, y, test_size=0.2, random_state=42)
model_multi = LinearRegression()
model_multi.fit(X_train_multi, y_train_multi)
y_pred_multi = model_multi.predict(X_test_multi)
print("\nPasso 6: Regressão Linear Múltipla")
print(f"Modelo treinado com {', '.join(feature_cols)}.")

# Passo 7: Análise dos Coeficientes
print("\nPasso 7: Análise dos Coeficientes")
coefs = pd.DataFrame(model_multi.coef_, index=feature_cols, columns=['Coeficiente'])
print(coefs)
print("Interpretação:")
print(f"- square_footage: {coefs.loc['square_footage', 'Coeficiente']:.2f} kWh/m² (maior área aumenta consumo devido a mais equipamentos/luzes).")
print(f"- avg_temperature: {coefs.loc['avg_temperature', 'Coeficiente']:.2f} kWh/°C (temperaturas mais altas aumentam uso de HVAC).")
print(f"- num_occupants: {coefs.loc['num_occupants', 'Coeficiente']:.2f} kWh/pessoa (mais pacientes/funcionários, maior consumo).")
print(f"- appliances_used: {coefs.loc['appliances_used', 'Coeficiente']:.2f} kWh/unidade (mais equipamentos médicos aumentam consumo).")
for col in [c for c in feature_cols if c.startswith('building_type_')]:
    print(f"- {col}: {coefs.loc[col, 'Coeficiente']:.2f} kWh (impacto relativo ao tipo base, ex.: clínica pequena).")
print("Impacto: Variáveis com maiores coeficientes (em valor absoluto) têm maior impacto por unidade.")
if any(coefs['Coeficiente'] < 0):
    print("Sinal inesperado: Coeficientes negativos (ex.: temperatura reduzindo consumo) podem indicar menos uso de aquecimento ou dados contraintuitivos.")

# Passo 8: Diagnóstico do Modelo (Resíduos)
# Verificar tipos de dados antes de statsmodels
print("\nPasso 8: Diagnóstico dos Resíduos")
print("Tipos de dados em X_train_multi:\n", X_train_multi.dtypes)
print("Primeiras linhas de X_train_multi:\n", X_train_multi.head())
X_train_multi_sm = sm.add_constant(X_train_multi)
print("Tipos de dados em X_train_multi_sm:\n", X_train_multi_sm.dtypes)
# Garantir que todos os dados sejam numéricos
X_train_multi_sm = X_train_multi_sm.astype(float)
y_train_multi = y_train_multi.astype(float)
model_sm = sm.OLS(y_train_multi, X_train_multi_sm).fit()
residuals = model_sm.resid
# Homoscedasticidade: Teste Breusch-Pagan
bp_test = het_breuschpagan(residuals, X_train_multi_sm)
print(f"Teste Breusch-Pagan (Homoscedasticidade): p-valor = {bp_test[1]:.4f}")
print("Se p > 0.05, assume-se homoscedasticidade.")
# Normalidade: Teste Shapiro-Wilk e QQ-plot
shapiro_test = shapiro(residuals)
print(f"Teste Shapiro-Wilk (Normalidade): p-valor = {shapiro_test[1]:.4f}")
print("Se p > 0.05, resíduos são aproximadamente normais.")
plt.figure(figsize=(6, 4))
probplot(residuals, dist="norm", plot=plt)
plt.title('QQ-Plot dos Resíduos')
plt.savefig('qq_plot_residuals.png')
plt.close()
# Gráfico de resíduos vs. preditos
plt.figure(figsize=(6, 4))
plt.scatter(model_multi.predict(X_train_multi), residuals, alpha=0.5)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Valores Preditos'); plt.ylabel('Resíduos')
plt.title('Resíduos vs. Preditos')
plt.savefig('residuals_vs_predicted.png')
plt.close()

# Passo 9: Validação Cruzada
cv_scores = cross_val_score(model_multi, X_multi, y, cv=5, scoring='r2')
cv_rmse = np.sqrt(-cross_val_score(model_multi, X_multi, y, cv=5, scoring='neg_mean_squared_error'))
print("\nPasso 9: Validação Cruzada (k=5)")
print(f"R² médio (CV): {cv_scores.mean():.2f} ± {cv_scores.std():.2f}")
print(f"RMSE médio (CV): {cv_rmse.mean():.2f} ± {cv_rmse.std():.2f}")
print("Comparação: R² e RMSE de CV vs. teste indicam generalização do modelo.")

# Passo 10: Aplicação no Negócio
print("\nPasso 10: Aplicação no Negócio")
print("Aplicação: O modelo prevê o consumo mensal de energia em unidades hospitalares com base em área, temperatura, ocupantes, equipamentos e tipo de unidade.")
print("Benefícios:")
print("- Planejamento de custos: Previsões precisas reduzem desperdício energético.")
print("- Sustentabilidade: Otimiza uso de energia, alinhando com metas ambientais.")
print("- Gestão hospitalar: Ajusta consumo conforme demanda (ex.: mais pacientes na UTI).")
print("Limitações:")
print("- Dados podem não capturar surtos (ex.: pandemias) ou especificidades de alas hospitalares.")
print("- Variáveis externas (ex.: preço da energia, manutenção de equipamentos) não estão no modelo.")
print("- Generalização limitada se o dataset for de poucos hospitais ou tipos de unidade.")