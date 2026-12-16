import os
import json
import joblib
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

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
DATA_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_FILES = {
    "Regresión Logística (Clásico)": "Regresion_Logistica.joblib",
    "Random Forest (Ensamble)": "Random_Forest.joblib",
    "Red Neuronal MLP (Deep Learning)": "Red_Neuronal_MLP.joblib"
}

@st.cache_resource
def cargar_o_entrenar_modelos():
    # 1. Intentar cargar modelos .joblib si son compatibles con la versión de scikit-learn del servidor
    cargados = {}
    metricas = {}
    ruta_metricas = os.path.join(MODEL_DIR, "metricas_modelos.json")
    if os.path.exists(ruta_metricas):
        try:
            with open(ruta_metricas, "r", encoding="utf-8") as f:
                metricas = json.load(f)
        except Exception:
            metricas = {}

    carga_exitosa = True
    for etiqueta, archivo in MODEL_FILES.items():
        ruta = os.path.join(MODEL_DIR, archivo)
        if os.path.exists(ruta):
            try:
                cargados[etiqueta] = joblib.load(ruta)
            except Exception:
                carga_exitosa = False
                break
        else:
            carga_exitosa = False
            break

    if carga_exitosa and len(cargados) == 3:
        return cargados, metricas

    # 2. Si hay incompatibilidad de versión de scikit-learn, entrenar directamente desde el CSV
    if not os.path.exists(DATA_PATH):
        return {}, metricas

    df = pd.read_csv(DATA_PATH)
    if "customerID" in df.columns:
        df.drop(columns=["customerID"], inplace=True)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(transformers=[
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols)
    ])

    clfs = {
        "Regresión Logística (Clásico)": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Random Forest (Ensamble)": RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=42),
        "Red Neuronal MLP (Deep Learning)": MLPClassifier(
            hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
            alpha=0.001, max_iter=300, early_stopping=True, random_state=42
        )
    }

    entrenados = {}
    metricas_calc = {}
    for etiqueta, clf in clfs.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
        pipe.fit(X_train, y_train)
        entrenados[etiqueta] = pipe
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        metricas_calc[etiqueta] = {
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Precision": round(float(precision_score(y_test, y_pred)), 4),
            "Recall": round(float(recall_score(y_test, y_pred)), 4),
            "F1_Score": round(float(f1_score(y_test, y_pred)), 4),
            "ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4)
        }

    return entrenados, (metricas if metricas else metricas_calc)

modelos, metricas_modelos = cargar_o_entrenar_modelos()

tab1, tab2 = st.tabs(["🔮 Simulador de Predicción en Vivo", "📈 Comparativa de Modelos"])

with tab1:
    if not modelos:
        st.error(
            "No fue posible cargar los archivos `.joblib` por diferencia de versión de scikit-learn y "
            "no se encontró el archivo `WA_Fn-UseC_-Telco-Customer-Churn.csv` en la raíz del repositorio. "
            "Sube el archivo CSV a la raíz de tu repositorio en GitHub y reinicia la app."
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
    if metricas_modelos:
        df_m = pd.DataFrame(metricas_modelos).T
        st.subheader("Métricas Reales de Evaluación (Conjunto de Prueba)")
        st.dataframe(df_m, use_container_width=True)
        cols_graf = [c for c in ["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"] if c in df_m.columns]
        st.bar_chart(df_m[cols_graf])
    else:
        st.info("Sube el archivo `WA_Fn-UseC_-Telco-Customer-Churn.csv` o `metricas_modelos.json` para ver la comparativa.")
