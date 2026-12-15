
# -*- coding: utf-8 -*-
import io
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.stats import mannwhitneyu

warnings.filterwarnings("ignore")

# ==================== 页面配置 ====================
st.set_page_config(
    page_title="RLU分组散点图分析",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    max-width: 1450px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
div[data-testid="stMetric"] {
    background: #F5F8FC;
    border: 1px solid #E2E8F0;
    padding: 12px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.title("儿童组 vs 成年人组 RLU 信号分布分析")
st.caption("支持 Excel 上传和三列数据粘贴")

# ==================== 数据读取 ====================
def read_paste(text):
    """读取从Excel复制的制表符数据或逗号分隔数据。"""
    text = text.strip()
    if not text:
        return None

    for sep in ["\t", ",", ";"]:
        try:
            df = pd.read_csv(
                io.StringIO(text),
                sep=sep
            )
            if df.shape[1] >= 3:
                return df
        except Exception:
            pass

    try:
        df = pd.read_csv(
            io.StringIO(text),
            sep=r"\s{2,}",
            engine="python"
        )
        if df.shape[1] >= 3:
            return df
    except Exception:
        pass

    raise ValueError("无法识别数据格式，请检查是否为三列数据。")


def normalize_group(x):
    """统一组别名称。"""
    s = str(x).strip().lower()
    s = re.sub(r"[\s_\-]", "", s)

    child_words = [
        "儿童", "儿科", "小儿",
        "child", "children", "pediatric", "paediatric"
    ]

    adult_words = [
        "成年人", "成人", "成年",
        "adult", "adults"
    ]

    if any(w in s for w in child_words):
        return "儿童组"

    if any(w in s for w in adult_words):
        return "成年人组"

    return str(x).strip()


def find_col(columns, keywords):
    for col in columns:
        name = str(col).strip().lower()
        if any(k.lower() in name for k in keywords):
            return col
    return None


# ==================== 输入方式 ====================
mode = st.radio(
    "请选择数据输入方式",
    ["直接粘贴数据", "上传Excel文件"],
    horizontal=True
)

raw = None

if mode == "直接粘贴数据":

    pasted = st.text_area(
        "粘贴三列数据（样本编号、组别、RLU）",
        height=180,
        placeholder=(
            "样本编号\t组别\tRLU\n"
            "S001\t儿童\t125000\n"
            "S002\t儿童\t98000\n"
            "S003\t成人\t45000\n"
            "S004\t成人\t62000"
        )
    )

    if pasted.strip():
        try:
            raw = read_paste(pasted)
        except Exception as e:
            st.error(str(e))

else:

    file = st.file_uploader(
        "上传Excel文件",
        type=["xlsx", "xls"]
    )

    if file is not None:
        try:
            excel = pd.ExcelFile(file)

            sheet = st.selectbox(
                "选择工作表",
                excel.sheet_names
            )

            raw = pd.read_excel(
                file,
                sheet_name=sheet
            )

        except Exception as e:
            st.error(f"Excel读取失败：{e}")

if raw is None:
    st.info("请粘贴数据或上传Excel文件。")
    st.stop()

if raw.shape[1] < 3:
    st.error("数据至少需要三列。")
    st.stop()


# ==================== 列选择 ====================
st.subheader("数据列设置")

columns = list(raw.columns)

id_default = find_col(
    columns,
    ["样本编号", "样本号", "编号", "sample", "id"]
)

group_default = find_col(
    columns,
    ["组别", "分组", "年龄组", "group"]
)

rlu_default = find_col(
    columns,
    ["rlu", "信号值", "信号"]
)


def get_index(value):
    return columns.index(value) if value in columns else 0


c1, c2, c3 = st.columns(3)

with c1:
    id_col = st.selectbox(
        "样本编号列",
        columns,
        index=get_index(id_default)
    )

with c2:
    group_col = st.selectbox(
        "组别列",
        columns,
        index=get_index(group_default)
    )

with c3:
    rlu_col = st.selectbox(
        "RLU数值列",
        columns,
        index=get_index(rlu_default)
    )


# ==================== 数据清洗 ====================
df = raw[[id_col, group_col, rlu_col]].copy()

df.columns = ["样本编号", "原始组别", "RLU"]

df["样本编号"] = df["样本编号"].astype(str).str.strip()

df["组别"] = df["原始组别"].apply(normalize_group)

df["RLU"] = pd.to_numeric(
    df["RLU"].astype(str).str.replace(",", "", regex=False),
    errors="coerce"
)

original_n = len(df)

df = df.dropna(subset=["RLU"])

df = df[
    df["样本编号"].ne("") &
    df["样本编号"].ne("nan")
].copy()

df = df[
    df["组别"].isin(["儿童组", "成年人组"])
].copy()

if df.empty:
    st.error("没有识别到有效的儿童组或成年人组数据。")
    st.stop()

child = df.loc[
    df["组别"] == "儿童组", "RLU"
].to_numpy(dtype=float)

adult = df.loc[
    df["组别"] == "成年人组", "RLU"
].to_numpy(dtype=float)

if len(child) == 0 or len(adult) == 0:
    st.error("儿童组和成年人组都必须有有效样本。")
    st.stop()


# ==================== 绘图设置 ====================
st.subheader("图形设置")

c1, c2 = st.columns(2)

with c1:
    use_log = st.checkbox(
        "使用log10对数坐标",
        value=True
    )

with c2:
    title = st.text_input(
        "图标题",
        value="儿童组与成年人组 RLU 信号分布"
    )


# ==================== 描述性统计 ====================
def get_stats(x):
    return {
        "n": len(x),
        "median": np.median(x),
        "q1": np.percentile(x, 25),
        "q3": np.percentile(x, 75),
        "min": np.min(x),
        "max": np.max(x)
    }


cs = get_stats(child)
ads = get_stats(adult)

ratio = (
    cs["median"] / ads["median"]
    if ads["median"] != 0
    else np.nan
)

# 双侧 Mann-Whitney U 检验
u_stat, p_value = mannwhitneyu(
    child,
    adult,
    alternative="two-sided",
    method="auto"
)


def fmt(x):
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    return f"{x:.2f}"


def p_text(p):
    if p < 0.001:
        return "P < 0.001"
    return f"P = {p:.3f}"


# ==================== 统计结果展示 ====================
st.subheader("统计结果")

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "总样本数",
    f"N = {len(df)}"
)

m2.metric(
    "儿童组样本数",
    f"n = {cs['n']}",
    f"中位数：{fmt(cs['median'])}"
)

m3.metric(
    "成年人组样本数",
    f"n = {ads['n']}",
    f"中位数：{fmt(ads['median'])}"
)

m4.metric(
    "中位数比值",
    f"{ratio:.2f} 倍" if np.isfinite(ratio) else "无法计算",
    "儿童组 / 成年人组"
)

st.markdown(
    f"""
**Mann–Whitney U检验：** {p_text(p_value)}

**儿童组中位数：** {fmt(cs['median'])}

**成年人组中位数：** {fmt(ads['median'])}

**中位数比值：** {ratio:.2f} 倍（儿童组 / 成年人组）
"""
    if np.isfinite(ratio)
    else f"**Mann–Whitney U检验：** {p_text(p_value)}"
)


# ==================== 绘制散点图 ====================
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Arial Unicode MS",
    "DejaVu Sans"
]

plt.rcParams["axes.unicode_minus"] = False

# 对数坐标下仅绘制正数
if use_log:
    plot_df = df[df["RLU"] > 0].copy()

    if plot_df.empty:
        st.error("没有大于0的RLU数据，无法使用对数坐标。")
        st.stop()

    if (df["RLU"] <= 0).any():
        st.warning(
            f"对数坐标下排除了 {(df['RLU'] <= 0).sum()} 个非正数样本。"
            "统计检验仍使用全部有效数据。"
        )

else:
    plot_df = df.copy()


fig, ax = plt.subplots(
    figsize=(11.5, 8),
    dpi=160
)

fig.patch.set_facecolor("white")
ax.set_facecolor("white")

positions = [1, 2]

colors = [
    "#5798C2",
    "#F5A04D"
]

rng = np.random.default_rng(2026)

groups = [
    ("儿童组", positions[0], colors[0], cs),
    ("成年人组", positions[1], colors[1], ads)
]

for group_name, pos, color, stats in groups:

    values = plot_df.loc[
        plot_df["组别"] == group_name,
        "RLU"
    ].to_numpy(dtype=float)

    # 单个样本散点
    jitter = rng.uniform(
        -0.065,
        0.065,
        size=len(values)
    )

    ax.scatter(
        pos + jitter,
        values,
        s=62,
        color=color,
        edgecolors="#3C5265",
        linewidths=0.65,
        alpha=0.88,
        zorder=3
    )

    # 中位数横线
    ax.hlines(
        stats["median"],
        pos - 0.18,
        pos + 0.18,
        color="#1675AE",
        linewidth=3.2,
        zorder=5
    )

    # IQR竖线
    ax.vlines(
        pos,
        stats["q1"],
        stats["q3"],
        color="#1675AE",
        linewidth=4.2,
        zorder=5
    )

    # 中位数数值标注
    ax.annotate(
        f"Median = {fmt(stats['median'])}",
        xy=(pos + 0.19, stats["median"]),
        xytext=(8, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=10,
        color="#174A6E",
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.25",
            fc="white",
            ec="none",
            alpha=0.9
        ),
        zorder=7
    )


# X轴
ax.set_xlim(0.55, 2.55)

ax.set_xticks(positions)

ax.set_xticklabels(
    [
        f"儿童组\n(n = {cs['n']})",
        f"成年人组\n(n = {ads['n']})"
    ],
    fontsize=13,
    fontweight="semibold"
)

# Y轴
if use_log:
    ax.set_yscale("log")

    ax.set_ylabel(
        "RLU (log10 scale)",
        fontsize=15,
        labelpad=10
    )

else:
    ax.set_ylabel(
        "RLU",
        fontsize=15,
        labelpad=10
    )

ax.set_xlabel(
    "年龄组",
    fontsize=14,
    labelpad=12
)

# 标题
ax.set_title(
    title,
    fontsize=18,
    fontweight="bold",
    pad=62
)

# 网格
ax.grid(
    axis="y",
    which="major",
    linestyle="--",
    linewidth=0.9,
    color="#D9DEE7"
)

ax.grid(
    axis="y",
    which="minor",
    linestyle=":",
    linewidth=0.45,
    color="#E9EDF2"
)

ax.set_axisbelow(True)

# ==================== 图中统计信息 ====================
ratio_label = (
    f"{ratio:.2f}×"
    if np.isfinite(ratio)
    else "NA"
)

summary = (
    f"Total N = {len(df)}     |     "
    f"Median ratio (Child / Adult) = {ratio_label}     |     "
    f"Mann–Whitney U: {p_text(p_value)}"
)

ax.text(
    0.5,
    1.045,
    summary,
    transform=ax.transAxes,
    ha="center",
    va="bottom",
    fontsize=11.5,
    color="#263746",
    bbox=dict(
        boxstyle="round,pad=0.5",
        fc="#F3F6FA",
        ec="#DCE4EC",
        linewidth=0.8
    )
)

# 图例说明
ax.text(
    0.02,
    0.025,
    "横线：中位数；竖线：IQR（Q1–Q3）",
    transform=ax.transAxes,
    fontsize=10.5,
    color="#374151"
)

# 去掉上、右边框
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_linewidth(1.1)
ax.spines["bottom"].set_linewidth(1.1)

ax.tick_params(
    axis="both",
    labelsize=11,
    width=1,
    length=5
)

fig.tight_layout(
    rect=[0.02, 0.02, 0.98, 0.94]
)

# 展示图形
st.subheader("RLU信号分布图")

st.pyplot(
    fig,
    use_container_width=True
)


# ==================== 导出PNG ====================
png_buffer = io.BytesIO()

fig.savefig(
    png_buffer,
    format="png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

png_buffer.seek(0)

st.download_button(
    "下载高清PNG图片",
    data=png_buffer,
    file_name="儿童组_vs_成年人组_RLU散点图.png",
    mime="image/png"
)


# ==================== 导出Excel ====================
summary_df = pd.DataFrame([
    {
        "组别": "儿童组",
        "样本数": cs["n"],
        "中位数": cs["median"],
        "Q1": cs["q1"],
        "Q3": cs["q3"],
        "最小值": cs["min"],
        "最大值": cs["max"]
    },
    {
        "组别": "成年人组",
        "样本数": ads["n"],
        "中位数": ads["median"],
        "Q1": ads["q1"],
        "Q3": ads["q3"],
        "最小值": ads["min"],
        "最大值": ads["max"]
    }
])

test_df = pd.DataFrame([
    {"统计项目": "总样本数", "结果": len(df)},
    {"统计项目": "儿童组中位数", "结果": cs["median"]},
    {"统计项目": "成年人组中位数", "结果": ads["median"]},
    {"统计项目": "儿童组/成年人组中位数比值", "结果": ratio},
    {"统计项目": "Mann–Whitney U", "结果": u_stat},
    {"统计项目": "双侧P值", "结果": p_value}
])

excel_buffer = io.BytesIO()

with pd.ExcelWriter(
    excel_buffer,
    engine="openpyxl"
) as writer:

    df[["样本编号", "组别", "RLU"]].to_excel(
        writer,
        sheet_name="清洗后数据",
        index=False
    )

    summary_df.to_excel(
        writer,
        sheet_name="分组描述统计",
        index=False
    )

    test_df.to_excel(
        writer,
        sheet_name="组间检验",
        index=False
    )

excel_buffer.seek(0)

st.download_button(
    "下载统计结果Excel",
    data=excel_buffer,
    file_name="RLU分组统计分析结果.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)

st.caption(
    "注意：Mann–Whitney U检验比较的是两组数据分布，"
    "并非严格的中位数检验。应结合中位数、IQR和散点分布综合判断。"
)

plt.close(fig)
