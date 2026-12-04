"""6.5. Доля выживших по порту посадки."""
from analysis import load_titanic, survival_by_port, RESULTS

if __name__ == "__main__":
    df = load_titanic()
    shares = survival_by_port(df)
    RESULTS.mkdir(exist_ok=True)
    shares.to_csv(RESULTS / "survival_by_port.csv", index=False)
    print(shares.to_string(index=False))
    print("Пассажиры с неизвестным портом:", df["Embarked"].isna().sum())
    print("Их не относим к C, Q или S и не включаем в знаменатель этих групп.")
