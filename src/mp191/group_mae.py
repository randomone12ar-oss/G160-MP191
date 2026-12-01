import joblib
import pandas as pd


def mae_by_group(path="data/raw/later.csv"):
    pipe = joblib.load("models/model.joblib")  # v1 pipeline
    df = pd.read_csv(path)
    cols = ["distance_km", "tiffins", "handovers", "wait_at_station_min", "rider_age", "temp_c", "transport", "route_zone"]
    pred = pipe.predict(df[cols])
    df["err"] = (df["delivery_min"] - pred).abs()
    return df.groupby("route_zone")["err"].mean()


if __name__ == "__main__":
    print(mae_by_group())