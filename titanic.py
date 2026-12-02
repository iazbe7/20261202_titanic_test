"""以隨機森林預測 Titanic 乘客生存機率的 Streamlit App。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "titanic_clean.csv"
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked", "alone"]
NUMERIC_FEATURES = ["pclass", "age", "sibsp", "parch", "fare", "alone"]
CATEGORICAL_FEATURES = ["sex", "embarked"]


@st.cache_data
def load_data() -> pd.DataFrame:
    """讀取第一階段整理完成的 CSV。"""
    return pd.read_csv(DATA_FILE)


@st.cache_resource
def train_model(data: pd.DataFrame) -> Pipeline:
    """建立前處理與隨機森林模型，並使用整理後的資料訓練。"""
    preprocessor = ColumnTransformer(
        transformers=[
            ("類別欄位", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("數值欄位", "passthrough", NUMERIC_FEATURES),
        ]
    )
    model = Pipeline(
        steps=[
            ("前處理", preprocessor),
            (
                "隨機森林",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    model.fit(data[FEATURES], data["survived"])
    return model


def main() -> None:
    st.set_page_config(page_title="Titanic 生存預測", page_icon="🚢")
    st.title("🚢 Titanic 1202生存預測")
    st.write("輸入乘客資料，使用隨機森林模型估計生存可能性。")

    if not DATA_FILE.exists():
        st.error("找不到 titanic_clean.csv。請先執行 `python prepare_data.py` 產生資料檔。")
        st.stop()

    data = load_data()
    model = train_model(data)
    st.caption(f"模型已使用 {len(data)} 筆整理後資料訓練。")

    with st.form("passenger_form"):
        st.subheader("乘客資料")
        col1, col2 = st.columns(2)
        with col1:
            pclass = st.selectbox("船艙等級", [1, 2, 3], format_func=lambda value: f"{value} 等艙")
            sex = st.selectbox("性別", ["female", "male"], format_func=lambda value: "女性" if value == "female" else "男性")
            age = st.number_input("年齡", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
            fare = st.number_input("票價", min_value=0.0, max_value=600.0, value=32.0, step=1.0)
        with col2:
            sibsp = st.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=10, value=0, step=1)
            parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0, step=1)
            embarked = st.selectbox(
                "登船港口",
                ["S", "C", "Q"],
                format_func=lambda value: {"S": "南安普敦（S）", "C": "瑟堡（C）", "Q": "皇后鎮（Q）"}[value],
            )
            alone = st.checkbox("獨自旅行", value=True)

        submitted = st.form_submit_button("預測生存結果", type="primary")

    if submitted:
        passenger = pd.DataFrame(
            [
                {
                    "pclass": pclass,
                    "sex": sex,
                    "age": age,
                    "sibsp": sibsp,
                    "parch": parch,
                    "fare": fare,
                    "embarked": embarked,
                    "alone": int(alone),
                }
            ],
            columns=FEATURES,
        )
        prediction = int(model.predict(passenger)[0])
        survival_probability = float(model.predict_proba(passenger)[0][1])
        if prediction:
            st.success(f"模型預測：可能生還（估計機率 {survival_probability:.1%}）")
        else:
            st.warning(f"模型預測：可能未生還（估計生還機率 {survival_probability:.1%}）")
        st.caption("此結果是依歷史資料訓練的模型估計，並非個人命運的保證。")


if __name__ == "__main__":
    main()
