"""6.6. Число погибших и выживших по полу и классу."""
from analysis import load_titanic, class_survival_plot, save_figure, RESULTS

if __name__ == "__main__":
    df = load_titanic()
    counts = df.groupby(["Pclass", "Sex", "Survived"]).size().rename("Passengers")
    RESULTS.mkdir(exist_ok=True)
    counts.to_csv(RESULTS / "survival_by_class_sex.csv")
    print(counts.to_string())
    save_figure(class_survival_plot(df), "6_6_survival_by_class_sex.png")
    print("График: plots/6_6_survival_by_class_sex.png")
