# ============================================================================
# SVAR + Deep Learning para Modelos Interpretables en Energía
# ============================================================================
# Fecha: 2026-08-13
# Contexto: Forecasting de gas natural/petróleo/electricidad con interpretabilidad
# ============================================================================

# ----------------------------------------------------------------------------
# 0. Configuración y Paquetes
# ----------------------------------------------------------------------------

# Instalar paquetes (solo primera vez)
# install.packages(c("vars", "svars", "tsDyn", "forecast", 
#                    "tidyverse", "mlr3", "kernlab", "randomForest"))
# remotes::install_github("MatthieuStigler/tsDyn")   # ya no se necesita NVAR

library(vars)
library(svars)
library(tsDyn)
library(forecast)
library(tidyverse)
library(mlr3)          # opcional (no usado en este script)
library(kernlab)
library(randomForest)

set.seed(123)

# ----------------------------------------------------------------------------
# 1. Carga y Preparación de Datos (Ejemplo: Gas Natural)
# ----------------------------------------------------------------------------

T <- 300
ip  <- arima.sim(model = list(ar = c(0.8, -0.3)), n = T, sd = 0.02) + 100
oil <- arima.sim(model = list(ar = c(0.9)), n = T, sd = 0.05) + 80
inv <- arima.sim(model = list(ar = c(0.7, -0.2)), n = T, sd = 0.03) + 50
dem <- arima.sim(model = list(ar = c(0.85)), n = T, sd = 0.025) + 150

energy_data <- tibble(
  IP  = ip,
  OIL = oil,
  INV = inv,
  DEM = dem
)

# Visualizar series
energy_data %>%
  pivot_longer(everything()) %>%
  ggplot(aes(x = rep(1:T, 4), y = value)) +
  geom_line() +
  facet_wrap(~name, scales = "free_y", ncol = 2) +
  labs(title = "Series de Energía Simuladas",
       x = "Tiempo (meses)", y = "Valor") +
  theme_minimal()

# ----------------------------------------------------------------------------
# 2. Estimación VAR Reducido (Baseline)
# ----------------------------------------------------------------------------

var_select   <- VARselect(energy_data, lag.max = 8, type = "const")
optimal_lag  <- var_select$selection["SC"]   # BIC (más robusto)
print(paste("Lag óptimo (BIC):", optimal_lag))

var_model <- VAR(energy_data, p = 4, type = "const")
summary(var_model)

serial_test   <- serial.test(var_model, lags.pt = 12, type = "PT.asymptotic")
normality_test <- normality.test(var_model, multivariate.only = TRUE)

print("Test de autocorrelación:")
print(serial_test$serial)
print("Test de normalidad:")
print(normality_test$JB)

# ----------------------------------------------------------------------------
# 3. Identificación Estructural con svars
# ----------------------------------------------------------------------------

# Detectar inestabilidad estructural
stability(var_model, type = "OLS-CUSUM")
chow_test <- chow.test(var_model, SB = floor(T * 0.5))
print(chow_test)

# Identificación por heterocedasticidad (cambio de régimen)
break_point <- floor(T * 0.5)
svar_cv <- id.cv(var_model, SB = break_point)
print(svar_cv)

# Identificación por independencia (no Gaussianidad)
library(mvnormtest)
mshapiro.test(t(residuals(var_model)))   # si p < 0.05 → usar id.cvm

svar_cvm <- id.cvm(var_model)
print(svar_cvm)

# IRFs
irf_cv  <- irf(svar_cv,  n.ahead = 24, ortho = FALSE, cumul = FALSE)
irf_cvm <- irf(svar_cvm, n.ahead = 24, ortho = FALSE, cumul = FALSE)

plot(irf_cv,  main = "IRFs - Identificación CV (Heterocedasticidad)")
plot(irf_cvm, main = "IRFs - Identificación CVM (Independencia)")

# ----------------------------------------------------------------------------
# 4. Modelo No Lineal con tsDyn (NNET) – reemplaza NVAR
# ----------------------------------------------------------------------------

# NNET univariado para IP
nnet_model <- nnetTs(
  x = energy_data$IP,
  m = 3,          # lags
  size = 5,       # neuronas ocultas
  control = list(trace = FALSE, maxit = 500)
)
print(nnet_model)

nnet_forecast <- predict(nnet_model, n.ahead = 24)

plot(energy_data$IP, type = "l", main = "Forecast con Red Neuronal (tsDyn)")
lines((T+1):(T+24), nnet_forecast, col = "red", lwd = 2)
legend("topleft", legend = c("Histórico", "Forecast NN"), 
       col = c("black", "red"), lty = 1, lwd = 2)

# ----------------------------------------------------------------------------
# 5. Enfoque Híbrido: VAR + Neural Network en residuos
# ----------------------------------------------------------------------------

var_resid <- residuals(var_model)

# Modelar residuos con nnetTs (univariado por variable)
nnet_resid <- lapply(colnames(var_resid), function(v) {
  nnetTs(x = var_resid[, v], m = 2, size = 4,
         control = list(trace = FALSE, maxit = 300))
})
names(nnet_resid) <- colnames(var_resid)

# ----------------------------------------------------------------------------
# 6. ML Puro (Random Forest + Gaussian Process)
# ----------------------------------------------------------------------------
library(dplyr)
library(kernlab)
library(randomForest)

# 1. Crear data.frame limpio
energy_data_df <- data.frame(
  IP  = as.numeric(energy_data$IP),
  OIL = as.numeric(energy_data$OIL),
  INV = as.numeric(energy_data$INV),
  DEM = as.numeric(energy_data$DEM)
)

# 2. Crear lags y eliminar NAs
ml_data <- energy_data_df %>%
  mutate(
    lag1_IP = dplyr::lag(IP, 1),
    lag2_IP = dplyr::lag(IP, 2),
    lag3_IP = dplyr::lag(IP, 3)
  ) %>%
  tidyr::drop_na()

cat("Filas totales en ml_data después de drop_na(): ", nrow(ml_data), "\n")

if (nrow(ml_data) < 10) {
  stop("ERROR: Muy pocas filas después de drop_na(). Revisar datos.")
}

# 3. Train/Test split
split_point <- floor(nrow(ml_data) * 0.8)

train_data <- ml_data[1:split_point, , drop = FALSE]
test_data  <- ml_data[(split_point + 1):nrow(ml_data), , drop = FALSE]

cat("Filas en train_data: ", nrow(train_data), "\n")
cat("Filas en test_data: ", nrow(test_data), "\n")

x_vars <- c("lag1_IP", "lag2_IP", "lag3_IP", "OIL", "INV", "DEM")

# 4. Random Forest
rf_model <- randomForest(
  x = train_data[, x_vars, drop = FALSE],
  y = train_data$IP,
  ntree = 500,
  importance = TRUE
)

rf_pred <- predict(rf_model, newdata = test_data[, x_vars, drop = FALSE])

# 5. Gaussian Process
library(kernlab)

# Asegurar que x es una matriz
X_train <- as.matrix(train_data[, c("lag1_IP", "lag2_IP", "lag3_IP", "OIL", "INV", "DEM")])
y_train <- as.numeric(train_data$IP)

# Verificar dimensiones
cat("Dimensiones de X_train:", nrow(X_train), "x", ncol(X_train), "\n")
cat("Longitud de y_train:", length(y_train), "\n")

# Asegurar que no hay NAs
if (any(is.na(X_train)) | any(is.na(y_train))) {
  stop("ERROR: Hay NAs en los datos de entrenamiento")
}

# Entrenar el modelo
gpr_model <- ksvm(
  x = X_train,
  y = y_train,
  kernel = "rbfdot",
  type = "eps-svr",
  C = 1,
  epsilon = 0.1,
  cross = 5
)

# Predicción
X_test <- as.matrix(test_data[, c("lag1_IP", "lag2_IP", "lag3_IP", "OIL", "INV", "DEM")])
gpr_pred <- predict(gpr_model, newdata = X_test)
gpr_pred <- as.numeric(gpr_pred)

cat("Predicciones GPR generadas:", length(gpr_pred), "\n")

# ----------------------------------------------------------------------------
# 7. Validación Comparativa – métricas consistentes
# ----------------------------------------------------------------------------

# Predicciones del VAR (usamos el forecast del VAR para IP)
var_fcst <- predict(var_model, n.ahead = 24)
var_ip_fcst <- var_fcst$fcst$IP[, "fcst"]

# NNET forecast ya calculado
nnet_ip_fcst <- nnet_forecast

# Longitud del test set
n_test <- nrow(test_data)

eval_metrics <- tibble(
  Modelo = c("VAR", "NNET", "Random Forest", "GPR"),
  RMSE = c(
    sqrt(mean((var_ip_fcst[1:n_test] - test_data$IP)^2)),
    sqrt(mean((nnet_ip_fcst[1:n_test] - test_data$IP)^2)),
    sqrt(mean((rf_pred - test_data$IP)^2)),
    sqrt(mean((gpr_pred - test_data$IP)^2))
  ),
  MAE = c(
    mean(abs(var_ip_fcst[1:n_test] - test_data$IP)),
    mean(abs(nnet_ip_fcst[1:n_test] - test_data$IP)),
    mean(abs(rf_pred - test_data$IP)),
    mean(abs(gpr_pred - test_data$IP))
  )
)

print(eval_metrics)

# Test de equivalencia (NVAR eliminado → usamos NNET vs GPR)
errors_nnet <- abs(nnet_ip_fcst[1:n_test] - test_data$IP)
errors_gpr  <- abs(gpr_pred - test_data$IP)

t_test_result <- t.test(errors_nnet, errors_gpr, paired = TRUE)
print(paste("p-value (NNET vs GPR):", round(t_test_result$p.value, 4)))

# ----------------------------------------------------------------------------
# 8. Análisis de Impulso-Respuesta (Interpretabilidad)
# ----------------------------------------------------------------------------

irf_oil <- irf(svar_cv, n.ahead = 24, impulse = "OIL", response = "IP",
               ortho = FALSE, cumul = FALSE)
plot(irf_oil, main = "Respuesta de IP a Shock en Precio Petróleo")

fevd_result <- fevd(svar_cv, n.ahead = 24)
print(fevd_result)
plot(fevd_result, main = "FEVD - Contribución de Shocks")

# ----------------------------------------------------------------------------
# 9. Guardar Resultados
# ----------------------------------------------------------------------------

save(var_model, svar_cv, nnet_model, 
     file = "svar_dl_energy_models.RData")

write_csv(eval_metrics, "evaluation_metrics_energy.csv")

print("Análisis completado. Revisar gráficos y métricas.")