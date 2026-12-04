"""6.7. Квартили возраста, доля и количество выживших."""
from analysis import load_titanic, age_quartiles, age_summary, age_survival_plot, save_figure, RESULTS

if __name__ == "__main__":
    df, edges = age_quartiles(load_titanic())
    summary = age_summary(df)
    RESULTS.mkdir(exist_ok=True)
    summary.to_csv(RESULTS / "survival_by_age.csv")
    print("Квантильные границы:", edges)
    print(summary.to_string())
    print("Возраст неизвестен:", df["Age"].isna().sum())
    print("Выживших с неизвестным возрастом:", int(df.loc[df["Age"].isna(), "Survived"].sum()))
    save_figure(age_survival_plot(df), "6_7_survival_by_age.png")
    print("График: plots/6_7_survival_by_age.png")
