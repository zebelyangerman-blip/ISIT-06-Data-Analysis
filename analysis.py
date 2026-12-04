"""Небольшие функции для практических заданий 6.2–6.7."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "titanic.csv"
PLOTS = ROOT / "plots"
RESULTS = ROOT / "results"


def load_titanic(path=DATA):
    """Прочитать исходный CSV без заполнения или удаления пропусков."""
    titanic = pd.read_csv(path, sep=",")
    return pd.DataFrame(titanic)


def integer_sequence():
    """6.2: все целые числа от 1 до 10 включительно."""
    return np.arange(1, 11, dtype=int)


def maximum_age(df):
    """6.3: максимум известного возраста; неизвестные возраста не заменять нулём."""
    known_ages = df["Age"].dropna().to_numpy()
    if known_ages.size == 0:
        raise ValueError("В данных нет известного возраста.")
    return float(np.max(known_ages))


def female_passengers(df):
    """6.4: все строки женщин с сохранением исходных столбцов и индекса."""
    return df[df["Sex"] == "female"].copy()


def survival_by_port(df):
    """6.5: доля выживших среди пассажиров с известным портом посадки."""
    return (
        df[["Embarked", "Survived"]]
        .groupby("Embarked", as_index=False)["Survived"]
        .mean()
        .sort_values("Survived", ascending=False)
        .reset_index(drop=True)
    )


def age_quartiles(df):
    """6.7: добавить четыре квантильных интервала к копии датафрейма."""
    result = df.copy()
    result["Age_Range"], edges = pd.qcut(result["Age"], 4, retbins=True)
    return result, edges


def age_summary(df_with_ranges):
    """Численность, число выживших и их доля для каждого известного интервала."""
    return (
        df_with_ranges.groupby("Age_Range", observed=True)["Survived"]
        .agg(Passengers="count", Survivors="sum", Survival_Rate="mean")
    )


def class_survival_plot(df):
    """6.6: countplot по полу внутри каждого из трёх пассажирских классов."""
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharey=True)
    colors = {0: "#657D95", 1: "#DB914A"}
    for passenger_class, ax in zip((1, 2, 3), axes):
        sns.countplot(
            data=df[df["Pclass"] == passenger_class],
            x="Sex", hue="Survived", order=["male", "female"],
            hue_order=[0, 1], palette=colors, ax=ax,
        )
        ax.set_title(f"Класс {passenger_class}")
        ax.set_xlabel("Пол")
        ax.set_ylabel("Число пассажиров" if passenger_class == 1 else "")
        ax.set_xticks([0, 1], labels=["Мужчины", "Женщины"])
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        for container in ax.containers:
            ax.bar_label(container, padding=3, fontsize=9)
        ax.get_legend().remove()
    handles, _ = axes[0].get_legend_handles_labels()
    fig.legend(handles, ["Погибли", "Выжили"], loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 0.92), frameon=False)
    fig.suptitle("6.6. Выживаемость по полу и пассажирскому классу", y=0.99)
    axes[0].set_ylim(0, 330)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    return fig


def age_survival_plot(df_with_ranges):
    """6.7: доля по примеру методички и количество по формулировке задания."""
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    known = df_with_ranges.dropna(subset=["Age_Range"])
    order = df_with_ranges["Age_Range"].cat.categories
    labels = ["0,42–20,125", ">20,125–28", ">28–38", ">38–80"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
    sns.barplot(data=known, x="Age_Range", y="Survived", order=order,
                estimator="mean", errorbar=None, color="#4F7899", ax=axes[0])
    sns.barplot(data=known, x="Age_Range", y="Survived", order=order,
                estimator="sum", errorbar=None, color="#D69A58", ax=axes[1])
    axes[0].set_title("Доля выживших (пример методички)")
    axes[0].set_ylabel("Доля выживших в интервале")
    axes[0].set_ylim(0, 1)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_title("Число выживших (текст задания)")
    axes[1].set_ylabel("Число выживших пассажиров")
    axes[1].set_ylim(0, 100)
    axes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes:
        ax.set_xlabel("Возрастной интервал, лет")
        ax.set_xticks(range(4), labels=labels, rotation=15)
        for container in ax.containers:
            values = [bar.get_height() for bar in container]
            annotations = ([f"{v:.1%}" for v in values] if ax is axes[0]
                           else [str(int(v)) for v in values])
            ax.bar_label(container, labels=annotations, padding=3, fontsize=9)
    fig.suptitle("6.7. Выживаемость по квартилям возраста", y=0.99)
    fig.text(0.5, 0.02, "Учтены 714 известных возрастов; 177 пропущенных возрастов не включены в интервалы.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    return fig


def save_figure(fig, name):
    PLOTS.mkdir(exist_ok=True)
    fig.savefig(PLOTS / name, dpi=160, bbox_inches="tight")
    plt.close(fig)

