"""6.3. Максимальный известный возраст пассажира."""
from analysis import load_titanic, maximum_age

if __name__ == "__main__":
    df = load_titanic()
    print("Число пассажиров:", len(df))
    print("Известный возраст:", df["Age"].notna().sum())
    print("Пропуски возраста:", df["Age"].isna().sum())
    print("Максимальный известный возраст:", maximum_age(df))
