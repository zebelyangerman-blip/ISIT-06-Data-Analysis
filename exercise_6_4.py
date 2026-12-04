"""6.4. Отбор всех пассажирок."""
from analysis import load_titanic, female_passengers, RESULTS

if __name__ == "__main__":
    df = load_titanic()
    women = female_passengers(df)
    RESULTS.mkdir(exist_ok=True)
    women.to_csv(RESULTS / "women.csv", index=False)
    print("Число пассажирок:", len(women))
    print(women.to_string(index=False))
