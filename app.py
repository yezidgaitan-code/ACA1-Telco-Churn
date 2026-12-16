import os
import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="ACA 1 - Predicción de Churn (CRM)",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Sistema Predictivo de Abandono de Clientes (Telco Churn)")
st.markdown(
    "**Especialización en Inteligencia Artificial – CUN** | "
    "**Asignatura:** Aprendizaje Automático (55ES4) | "
    "**Autor:** Yezid Gaitán Marín"
)
st.divider()

MODEL_DIR = "modelos_entrenados"
MODEL_FILES = {
    "Regresión Logística (Clásico)": "Regresion_Logistica.joblib",
    "Random Forest (Ensamble)": "Random_Forest.joblib",
    "Red Neuronal MLP (Deep Learning)": "Red_Neuronal_MLP.joblib"
}

@st.cache_resource
def cargar_modelos():
    cargados = {}
    for etiqueta, archivo in MODEL_FILES.items():
        ruta = os.path.join(MODEL_DIR, archivo)
        if os.path.exists(ruta):
            cargados[etiqueta] = joblib.load(ruta)
    return cargados

modelos = cargar_modelos()
ruta_metricas = os.path.join(MODEL_DIR, "metricas_modelos.json")

tab1, tab2 = st.tabs(["🔮 Simulador de Predicción en Vivo", "📈 Comparativa de Modelos"])

with tab1:
    if not modelos:
        st.warning(
            "No se encontraron modelos entrenados en la carpeta `modelos_entrenados/`. "
            "Ejecute primero el notebook `ACA1_Telco_Churn_Modelado.ipynb` con el dataset real de Kaggle."
        )
    else:
        modelo_seleccionado = st.selectbox("Seleccione el algoritmo para la simulación:", list(modelos.keys()))

        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Género", ["Male", "Female"])
            senior = st.selectbox("Adulto Mayor (SeniorCitizen)", [0, 1])
            partner = st.selectbox("¿Tiene pareja?", ["Yes", "No"])
            dependents = st.selectbox("¿Tiene dependientes?", ["Yes", "No"])
            tenure = st.slider("Antigüedad (meses)", 0, 72, 12)
            phone = st.selectbox("Servicio Telefónico", ["Yes", "No"])

        with col2:
            multiple = st.selectbox("Múltiples Líneas", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Servicio de Internet", ["DSL", "Fiber optic", "No"])
            security = st.selectbox("Seguridad en Línea", ["No", "Yes", "No internet service"])
            backup = st.selectbox("Respaldo en Línea", ["No", "Yes", "No internet service"])
            protection = st.selectbox("Protección de Dispositivos", ["No", "Yes", "No internet service"])
            tech = st.selectbox("Soporte Técnico", ["No", "Yes", "No internet service"])

        with col3:
            tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            movies = st.selectbox("Streaming Películas", ["No", "Yes", "No internet service"])
            contract = st.selectbox("Tipo de Contrato", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Facturación Electrónica", ["Yes", "No"])
            payment = st.selectbox(
                "Método de Pago",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
            )
            monthly = st.number_input("Cargo Mensual (USD)", min_value=0.0, max_value=200.0, value=70.0)
            total = st.number_input("Cargo Total Acumulado (USD)", min_value=0.0, max_value=10000.0, value=float(tenure * monthly))

        if st.button("Calcular Riesgo de Abandono (Churn)", type="primary"):
            entrada = pd.DataFrame([{
                "gender": gender, "SeniorCitizen": senior, "Partner": partner,
                "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
                "MultipleLines": multiple, "InternetService": internet,
                "OnlineSecurity": security, "OnlineBackup": backup,
                "DeviceProtection": protection, "TechSupport": tech,
                "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
                "PaperlessBilling": paperless, "PaymentMethod": payment,
                "MonthlyCharges": monthly, "TotalCharges": total
            }])
            pipe = modelos[modelo_seleccionado]
            prob = float(pipe.predict_proba(entrada)[0][1])
            pred = int(pipe.predict(entrada)[0])

            st.subheader("Resultado de la Predicción")
            c_res1, c_res2 = st.columns(2)
            c_res1.metric("Probabilidad Estimada de Fuga", f"{prob*100:.2f}%")
            if pred == 1:
                c_res2.error("ALTO RIESGO DE ABANDONO (Churn = Sí)")
                st.info("Acción CRM sugerida: Ofrecer migración a contrato anual con descuento de retención y soporte prioritario.")
            else:
                c_res2.success("BAJO RIESGO DE ABANDONO (Churn = No)")
                st.info("Acción CRM sugerida: Mantener programa de fidelización estándar.")

with tab2:
    if os.path.exists(ruta_metricas):
        with open(ruta_metricas, "r", encoding="utf-8") as f:
            metricas = json.load(f)
        df_m = pd.DataFrame(metricas).T
        st.subheader("Métricas Reales de Evaluación (Conjunto de Prueba)")
        st.dataframe(df_m, use_container_width=True)
        st.bar_chart(df_m[["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]])
    else:
        st.info("Ejecute el notebook para generar el archivo `metricas_modelos.json` con los resultados reales.")
